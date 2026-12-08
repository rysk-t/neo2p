// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "scan_correct.h"
#include "motion_correct.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#define NEO2P_SCAN_AVX2 1
#include <immintrin.h>
#endif

namespace neo2p::scan {
namespace {

constexpr double pi = 3.14159265358979323846;
constexpr int blocks = 6, margin = 8;
constexpr double maxTau = 4, maxDelay = 6;
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

bool validShape(int w, int h, int lines) { return w > 0 && h > 0 && lines >= h; }

void centers(ScanGeometry& g) {
    for (int d = 0; d < 2; ++d) {
        double t = 0;
        g.center[d].resize(g.width);
        for (int x = 0; x < g.width; ++x) {
            g.center[d][x] = t + g.dwell[d][x] / 2;
            t += g.dwell[d][x];
        }
    }
}

double central(const std::vector<double>& d) {
    const int m = int(d.size()) / 2;
    for (int k = 0; k <= m; ++k) {
        if (m - k >= 0 && d[m - k] > 0) return d[m - k];
        if (m + k < int(d.size()) && d[m + k] > 0) return d[m + k];
    }
    return 0;
}

int zonesFor(int w) { return std::max(1, std::min(8, w / 48)); }

bool support(const ScanGeometry& g, int d, int x, int lag = 0) {
    if (x < margin || x + lag >= g.width - margin) return false;
    for (int k = 0; k <= lag; ++k)
        if (!g.measured(d, x + k)) return false;
    return true;
}

double averageDwell(const ScanGeometry& g, int d, int a, int b) {
    double sum = 0;
    int n = 0;
    for (int x = a; x < b; ++x)
        if (g.measured(d, x)) sum += g.dwell[d][x], ++n;
    return n ? sum / n : 0;
}

// Statistics of non-overlapping pairs of same-direction frames. Removing a static image
// by subtraction does not remove motion or calcium fluctuations; the fit allows a baseline.
struct Moment {
    double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    uint64_t n = 0;
    void add(double x, double y) { a += x; b += y; aa += x*x; bb += y*y; ab += x*y; ++n; }
    void merge(const Moment& m) { a += m.a; b += m.b; aa += m.aa; bb += m.bb; ab += m.ab; n += m.n; }
    double corr() const {
        if (n < 2) return std::numeric_limits<double>::quiet_NaN();
        const double v = (aa-a*a/n)*(bb-b*b/n);
        return v > 0 ? (ab-a*b/n)/std::sqrt(v) : std::numeric_limits<double>::quiet_NaN();
    }
};
using Lags = std::array<Moment, kLags+1>;
using Noise = std::vector<std::array<Lags, 2>>;
void merge(Noise& a, const Noise& b) {
    for (size_t z = 0; z < a.size(); ++z)
        for (int d = 0; d < 2; ++d)
            for (int k = 0; k <= kLags; ++k) a[z][d][k].merge(b[z][d][k]);
}

void accumulateNoise(const ScanGeometry& g, const std::vector<float>& a, const std::vector<float>& b,
                     int64_t ordinal, Noise& out, const ScanCorrection* correction) {
    const int w = g.width, nz = int(out.size());
    const std::array<bool,2> dense={std::all_of(g.dwell[0].begin(),g.dwell[0].end(),[](double v){return v>0;}),
                                    std::all_of(g.dwell[1].begin(),g.dwell[1].end(),[](double v){return v>0;})};
    std::vector<float> row(w), corrected(w);
    // Sample pairs of rows, so both directions have the same chance of being measured.
    for (int y = 0; y < g.height; ++y) {
        if ((y / 2) % 4 != 0) continue;
        const int d = g.direction(ordinal, y);
        for (int x = 0; x < w; ++x) row[x] = b[size_t(y)*w+x] - a[size_t(y)*w+x];
        const float* v = row.data();
        if (correction) {
            correction->row(d, row.data(), corrected.data());
            v = corrected.data();
        }
        for (int z = 0; z < nz; ++z) {
            const int x0 = z*w/nz, x1 = (z+1)*w/nz;
            for (int k = 0; k <= kLags; ++k) {
                Moment& m = out[z][d][k];
                const int begin=std::max(x0,margin),end=std::min(x1,w-margin)-k;
                if(dense[d]){
                    for(int x=begin;x<end;++x)
                        if(std::isfinite(v[x])&&std::isfinite(v[x+k]))m.add(v[x],v[x+k]);
                }else{
                    for (int x=begin;x<end;++x)
                        if (support(g, d, x, k) && std::isfinite(v[x]) && std::isfinite(v[x+k])) m.add(v[x], v[x+k]);
                }
            }
        }
    }
}

// Correlation of a filtered white process averaged over two nonoverlapping time boxes.
// The common variance of the unaveraged exponential process cancels.
double boxCorrelation(double a, double b, double between, double tau) {
    if (tau <= 0 || a <= 0 || b <= 0) return 0;
    const double ra = -std::expm1(-a/tau), rb = -std::expm1(-b/tau);
    const double va = 2*tau/(a*a)*(a-tau*ra), vb = 2*tau/(b*b)*(b-tau*rb);
    return tau*tau/(a*b)*ra*rb*std::exp(-std::max(0.0, between)/tau)/std::sqrt(va*vb);
}

using Curve = std::array<double, kLags>;
using Model = std::vector<std::array<Curve, 2>>;
Model noiseModel(const ScanGeometry& g, int nz, double tau) {
    Model m(nz);
    for (int z = 0; z < nz; ++z)
        for (int d = 0; d < 2; ++d)
            for (int k = 1; k <= kLags; ++k) {
                double sum = 0;
                int n = 0;
                for (int x = z*g.width/nz; x+k < (z+1)*g.width/nz; ++x) {
                    if (!support(g, d, x, k)) continue;
                    const double a = g.dwell[d][x], b = g.dwell[d][x+k];
                    const double between = g.center[d][x+k]-g.center[d][x]-(a+b)/2;
                    sum += boxCorrelation(a, b, between, tau);
                    ++n;
                }
                m[z][d][k-1] = n ? sum/n : 0;
            }
    return m;
}

// Fit an independent amplitude and constant baseline for each zone/direction, using lags
// 1..5 (lag zero may include white electronics noise). Only decaying, positive covariance
// is evidence for the PMT model. The units do not depend on the unknown noise amplitude.
struct NoiseFit { double tau = 0, loss = 1, contrast = 0; int groups = 0; };
NoiseFit fitNoise(const Noise& obs, const std::vector<Model>& models) {
    NoiseFit f;
    double energy = 0;
    struct Group { size_t z; int d; Curve y; };
    std::vector<Group> groups;
    for (size_t z = 0; z < obs.size(); ++z)
        for (int d = 0; d < 2; ++d) {
            Curve y{};
            bool ok = true;
            for (int k = 1; k <= kLags; ++k) {
                y[k-1] = obs[z][d][k].corr();
                ok = ok && obs[z][d][k].n >= 128 && std::isfinite(y[k-1]);
            }
            const double c = y[0]-(y[3]+y[4])/2;
            if (!ok || c < 0.008) continue;
            f.contrast += c;
            const double mean = std::accumulate(y.begin(), y.end(), 0.0)/kLags;
            for (double& v : y) v -= mean, energy += v*v;
            groups.push_back({z,d,y});
        }
    f.groups = int(groups.size());
    if (groups.empty() || energy <= 0) return f;
    f.contrast /= groups.size();
    for (size_t i = 0; i < models.size(); ++i) {
        double error = 0;
        for (const Group& q : groups) {
            Curve x = models[i][q.z][q.d];
            const double mean = std::accumulate(x.begin(), x.end(), 0.0)/kLags;
            double xx = 0, xy = 0;
            for (int k = 0; k < kLags; ++k) x[k] -= mean, xx += x[k]*x[k], xy += x[k]*q.y[k];
            const double amp = xx > 1e-30 ? std::max(0.0, xy/xx) : 0;
            for (int k = 0; k < kLags; ++k) {
                const double r = q.y[k] - amp*x[k];
                error += r*r;
            }
        }
        if (error/energy < f.loss) f.loss = error/energy, f.tau = (i+1)*0.05;
    }
    return f;
}

double uncertainty(const std::vector<double>& values, double floor) {
    if (values.size() < 3) return std::numeric_limits<double>::infinity();
    const double mean = std::accumulate(values.begin(), values.end(), 0.0)/values.size();
    double v = 0;
    for (double x : values) v += (x-mean)*(x-mean);
    // Student t critical value for 3..6 blocks (approximate, blocks are not independent pixels).
    const double t = values.size() == 3 ? 4.303 : values.size() == 4 ? 3.182 : values.size() == 5 ? 2.776 : 2.571;
    return std::max(floor, t*std::sqrt(v/(values.size()*(values.size()-1))));
}

Estimate noiseEstimate(const ScanGeometry& g, const std::array<Noise, blocks>& part, const Noise& all) {
    std::vector<Model> models;
    for (int i = 1; i <= int(maxTau/0.05); ++i) models.push_back(noiseModel(g, int(all.size()), i*0.05));
    const NoiseFit f = fitNoise(all, models);
    std::vector<double> estimates;
    for (const Noise& p : part) {
        const NoiseFit q = fitNoise(p, models);
        if (q.groups && q.contrast >= 0.012 && q.loss < 0.25) estimates.push_back(q.tau);
    }
    Estimate out;
    out.value = f.tau; out.loss = f.loss; out.blocks = int(estimates.size());
    const double u = uncertainty(estimates, 0.05);
    out.lo = std::max(0.0, f.tau-u); out.hi = std::min(maxTau, f.tau+u);
    if (f.contrast < 0.012 || f.groups < 2) out.reason = "no measurable decaying positive noise covariance";
    else if (f.loss >= 0.15) out.reason = "noise covariance does not fit the box/exponential model";
    else if (out.lo <= 0.05 || out.hi >= maxTau || u > std::max(0.25, 0.5*f.tau))
        out.reason = "noise time constant not resolved by temporal blocks";
    else out.valid = true;
    return out;
}

using Images = std::array<std::vector<float>, 2>;

// Pair the images at a common y. If a row has been measured only in one direction,
// interpolate the opposite direction using both neighboring rows (not a one-row offset).
bool paired(const ScanGeometry& g, const Images& im, int y, int x, double& a, double& b) {
    if (!g.measured(0,x) || !g.measured(1,x)) return false;
    double v[2];
    for (int d = 0; d < 2; ++d) {
        v[d] = im[d][size_t(y)*g.width+x];
        if (!std::isfinite(v[d])) {
            if (y == 0 || y == g.height-1) return false;
            v[d] = (double(im[d][size_t(y-1)*g.width+x])+im[d][size_t(y+1)*g.width+x])/2;
            if (!std::isfinite(v[d])) return false;
        }
    }
    a = v[0]; b = v[1];
    return true;
}

using cf=std::complex<float>;
using cd=std::complex<double>;
class RowFft {
    core::motion::Fft2 fft_;
    int n_, m_;
    std::vector<cf> chirp_, kernel_, work_;
public:
    explicit RowFft(int n):n_(n),m_(n) {
        if(n&(n-1)) {
            // Bluestein: exact width DFT for the portable radix-2 backend.
            m_=1;while(m_<2*n-1)m_*=2;
            chirp_.resize(n);kernel_.resize(m_);work_.resize(m_);
            for(int k=0;k<n;++k){chirp_[k]=std::polar(1.,-pi*double(k)*k/n);kernel_[k]=std::conj(chirp_[k]);if(k)kernel_[m_-k]=kernel_[k];}
        }
        fft_.init(m_,1);
        if(m_!=n_)fft_.forward(kernel_.data());
    }
    template<class T> void transform(const T* row,std::vector<cf>& out){
        if(m_==n_){for(int x=0;x<n_;++x)out[x]=float(row[x]);fft_.forward(out.data());return;}
        std::fill(work_.begin(),work_.end(),cf{});
        for(int x=0;x<n_;++x)work_[x]=float(row[x])*chirp_[x];
        fft_.forward(work_.data());for(int x=0;x<m_;++x)work_[x]*=kernel_[x];fft_.inverse(work_.data());
        for(int x=0;x<n_;++x)out[x]=work_[x]*chirp_[x];
    }
};
struct Spectrum {
    std::complex<double> cross{};
    double aa = 0, bb = 0;
    int n = 0;
    void add(std::complex<double> a, std::complex<double> b) { cross += a*std::conj(b); aa += std::norm(a); bb += std::norm(b); ++n; }
    void merge(const Spectrum& s) { cross += s.cross; aa += s.aa; bb += s.bb; n += s.n; }
};
struct PhasePoint { double w0, w1, phase, weight; };
using Spectra = std::vector<std::vector<Spectrum>>;

struct PhaseData {
    std::vector<PhasePoint> all; std::array<std::vector<PhasePoint>, blocks> part;
    std::vector<int> allZones;std::array<std::vector<int>,blocks> partZones;
};
PhaseData phaseData(const ScanGeometry& g, const Images& im, int nz,bool zones=false,int threads=0,bool reference=false) {
    std::array<Spectra, blocks> groups;
    Spectra all(nz);
    for (auto& s : groups) s.resize(nz);
    auto zone=[&](int z) {
        const int a = std::max(z*g.width/nz, margin), b = std::min((z+1)*g.width/nz, g.width-margin);
        const int n = b-a, nk = int(n*0.42);
        if (n < 20 || nk < 2) return;
        for (auto& s : groups) s[z].resize(nk);
        all[z].resize(nk);
        std::vector<double> window(n), v0(n), v1(n);
        std::unique_ptr<RowFft> fft;
        std::vector<cf> f(n),r(n);
        std::vector<cd> basis;
        if(reference)basis.resize(size_t(n)*nk);else fft=std::make_unique<RowFft>(n);
        for (int x = 0; x < n; ++x) {
            window[x] = std::pow(std::sin(pi*(x+0.5)/n), 2);
            if(reference)for(int k=1;k<=nk;++k)basis[size_t(k-1)*n+x]=std::polar(1.,-2*pi*k*x/n);
        }
        for (int y = 1; y < g.height-1; ++y) {
            double sw = 0, ma = 0, mb = 0;
            int m = 0;
            for (int x = 0; x < n; ++x) {
                double f = 0, r = 0;
                if (paired(g, im, y, a+x, f, r)) {
                    v0[x] = f; v1[x] = r;
                    sw += window[x]; ma += window[x]*f; mb += window[x]*r; ++m;
                } else v0[x] = v1[x] = nan;
            }
            if (m < 0.85*n || sw <= 0) continue;
            ma /= sw; mb /= sw;
            for (int x = 0; x < n; ++x) {
                if (std::isfinite(v0[x])) v0[x] = window[x]*(v0[x]-ma), v1[x] = window[x]*(v1[x]-mb);
                else v0[x] = v1[x] = 0; // common missing support, never a gap's stored value
            }
            auto& s = groups[std::min(blocks-1, y*blocks/g.height)][z];
            if(reference){
                for(int k=0;k<nk;++k){cd a{},b{};for(int x=0;x<n;++x){a+=v0[x]*basis[size_t(k)*n+x];b+=v1[x]*basis[size_t(k)*n+x];}s[k].add(a,b);}
            }else{
                fft->transform(v0.data(),f);fft->transform(v1.data(),r);
                for (int k = 0; k < nk; ++k) s[k].add(cd(f[k+1]),cd(r[k+1]));
            }
        }
        for (const auto& s : groups)
            for (int k = 0; k < nk; ++k) all[z][k].merge(s[z][k]);
    };
    // Each x-zone has its own FFT workspace and accumulates its y bands in
    // the same order. Scheduling therefore does not change the spectra.
    core::motion::ThreadPool pool(std::clamp(threads>0?threads:int(std::thread::hardware_concurrency()),1,nz));
    pool.run(nz,zone);
    auto points = [&](const Spectra& ss,std::vector<int>& zi) {
        std::vector<PhasePoint> p;
        for (int z = 0; z < nz; ++z) {
            const int a = std::max(z*g.width/nz, margin), b = std::min((z+1)*g.width/nz, g.width-margin);
            const double d0 = averageDwell(g,0,a,b), d1 = averageDwell(g,1,a,b);
            if (d0 <= 0 || d1 <= 0) continue;
            double peak = 0;
            for (const Spectrum& s : ss[z]) peak = std::max(peak, std::sqrt(s.aa*s.bb));
            if (peak <= 0) continue;
            for (size_t k = 0; k < ss[z].size(); ++k) {
                const Spectrum& s = ss[z][k];
                const double power = std::sqrt(s.aa*s.bb);
                if (s.n < 5 || power < 0.001*peak) continue;
                const double coherence = std::abs(s.cross)/power;
                if (coherence < 0.25) continue;
                const double w = 2*pi*(k+1)/(b-a);
                p.push_back({w/d0,w/d1,std::arg(s.cross),coherence*coherence*std::sqrt(power/peak)});
                if(zones)zi.push_back(z);
            }
        }
        return p;
    };
    PhaseData result;
    result.all = points(all,result.allZones);
    for (int k = 0; k < blocks; ++k) result.part[k] = points(groups[k],result.partZones[k]);
    return result;
}

// Phase of F*conj(B). Fit e=delay+tau rather than delay itself: at low frequency the
// curvature atan(w*tau)-w*tau vanishes, so e is the only identifiable parameter.
double phaseLoss(const std::vector<PhasePoint>& p, double e, double tau) {
    double loss = 0, sum = 0;
    for (const PhasePoint& q : p) {
        const double model = (q.w0+q.w1)*(e-tau)+std::atan(q.w0*tau)+std::atan(q.w1*tau);
        loss += q.weight*(1-std::cos(q.phase+model)); sum += q.weight;
    }
    return sum > 0 ? loss/sum : 2;
}

struct PhaseFit { double e = 0, tau = 0, loss = 2; };
PhaseFit fitPhase(const std::vector<PhasePoint>& p, double fixedTau = -1) {
    PhaseFit best;
    if (p.size() < 6) return best;
    auto trial = [&](double e, double tau) {
        if (e < -maxDelay || e > maxDelay || tau < 0 || tau > maxTau) return;
        const double loss = phaseLoss(p,e,tau);
        if (loss < best.loss) best = {e,tau,loss};
    };
    for (int i = -24; i <= 24; ++i)
        if (fixedTau >= 0) trial(i*0.25,fixedTau);
        else for (int j = 0; j <= 20; ++j) trial(i*0.25,j*0.2);
    for (double step : {0.1, 0.04, 0.015, 0.005}) {
        for (int i = 0; i < 30; ++i) {
            const PhaseFit old = best;
            for (int a = -1; a <= 1; ++a)
                for (int b = fixedTau >= 0 ? 0 : -1; b <= (fixedTau >= 0 ? 0 : 1); ++b)
                    trial(old.e+a*step,old.tau+b*step);
            if (best.loss >= old.loss) break;
        }
    }
    return best;
}

// Linearized local uncertainty in addition to repeatability between bands of rows.
// This rejects a narrow-band phase fit even if every band has the same degeneracy.
std::array<double,2> phaseUncertainty(const std::vector<PhasePoint>& p, const PhaseFit& f, bool joint) {
    double aa = 0, ab = 0, bb = 0, sw = 0, sw2 = 0;
    for (const PhasePoint& q : p) {
        const double a = q.w0+q.w1;
        const double b = q.w0/(1+q.w0*q.w0*f.tau*f.tau)+q.w1/(1+q.w1*q.w1*f.tau*f.tau)-a;
        aa += q.weight*a*a; ab += q.weight*a*b; bb += q.weight*b*b;
        sw += q.weight; sw2 += q.weight*q.weight;
    }
    const double n = sw2 > 0 ? sw*sw/sw2 : 0;
    const double inf = std::numeric_limits<double>::infinity();
    if (n <= 3 || aa <= 0) return {inf,inf};
    const double scale = 1.96*std::sqrt(std::max(1e-5,2*f.loss)*sw/(n-(joint?2:1)));
    if (!joint) return {scale/std::sqrt(aa),0};
    const double det = aa*bb-ab*ab;
    if (det <= 1e-12) return {inf,inf};
    // For delta=e-tau, transform the covariance as well.
    return {scale*std::sqrt((aa+bb+2*ab)/det),scale*std::sqrt(aa/det)};
}

Estimate phaseInterval(const PhaseFit& f, bool tau, bool joint, const std::vector<double>& part, double local) {
    Estimate e;
    e.value = tau ? f.tau : joint ? f.e-f.tau : f.e;
    const double u = std::max(local, uncertainty(part,0.025));
    e.lo = tau ? std::max(0.0,e.value-u) : e.value-u;
    e.hi = tau ? std::min(maxTau,e.value+u) : e.value+u;
    e.loss = f.loss; e.blocks = int(part.size());
    if (f.loss > 0.25 || std::abs(f.e) >= maxDelay-0.05) e.reason = "weak or inconsistent cross-spectrum";
    else if (!std::isfinite(u) || (tau ? e.lo <= 0.05 || e.hi >= maxTau || u > 0.5*f.tau : u > 0.7))
        e.reason = joint ? "low-frequency degeneracy: delay + tau is better constrained" : "effective phase not stable across row bands";
    else e.valid = true;
    return e;
}

void estimatePhase(const PhaseData& p, ScanEstimate& e) {
    const PhaseFit joint = fitPhase(p.all), effective = fitPhase(p.all,0);
    std::vector<double> taus, deltas, phases;
    for (const auto& b : p.part) {
        const PhaseFit j = fitPhase(b), f = fitPhase(b,0);
        if (j.loss < 0.25) taus.push_back(j.tau), deltas.push_back(j.e-j.tau);
        if (f.loss < 0.25) phases.push_back(f.e);
    }
    const auto u = phaseUncertainty(p.all,joint,true);
    e.jointTau = phaseInterval(joint,true,true,taus,u[1]);
    e.jointDelay = phaseInterval(joint,false,true,deltas,u[0]);
    e.effective = phaseInterval(effective,false,false,phases,phaseUncertainty(p.all,effective,false)[0]);
    if (!e.jointDelay.valid) {
        e.jointTau.valid = false;
        if (e.jointTau.reason.empty()) e.jointTau.reason = "joint delay is not resolved";
    }
    if (!e.jointTau.valid) {
        e.jointDelay.valid = false;
        if (e.jointDelay.reason.empty()) e.jointDelay.reason = "joint tau is not resolved";
    }
    const bool agree=tauEvidenceAgrees(e.noiseTau,e.jointTau);
    if (agree) {
        // Independent noise calibration, then fit the delay conditional on it. Verify
        // that the directional spectra also permit this tau and the delay is stable.
        const PhaseFit c = fitPhase(p.all,e.noiseTau.value);
        std::vector<double> ds;
        for (const auto& b : p.part) {
            const auto f = fitPhase(b,e.noiseTau.value);
            if (f.loss < 0.25) ds.push_back(f.e-f.tau);
        }
        auto ci = phaseInterval(c,false,true,ds,phaseUncertainty(p.all,c,false)[0]);
        // Include the effect of the noise calibration's uncertainty on the conditional delay.
        const auto lo = fitPhase(p.all,e.noiseTau.lo), hi = fitPhase(p.all,e.noiseTau.hi);
        ci.lo += std::min({0.0,lo.e-lo.tau-ci.value,hi.e-hi.tau-ci.value});
        ci.hi += std::max({0.0,lo.e-lo.tau-ci.value,hi.e-hi.tau-ci.value});
        if (ci.valid && std::max(ci.value-ci.lo,ci.hi-ci.value)>0.7) {
            ci.valid = false;
            ci.reason = "conditional delay uncertainty including noise tau is too large";
        }
        e.conditionalDelay = ci;
        if (ci.valid && c.loss <= joint.loss+0.025) {
            e.tau = e.noiseTau.value; e.delay = c.e-c.tau; e.apply = true;
            e.method = "noise tau, directional phase conditional on tau";
            return;
        }
    }
    const char* rejected= !e.noiseTau.valid&&!e.jointTau.valid?"neither independent tau estimate resolved":
        !e.noiseTau.valid?"independent noise tau not resolved":!e.jointTau.valid?"independent directional tau not resolved":
        !agree?"independent tau estimates disagree":"conditional delay not resolved";
    if (e.effective.valid) {
        e.delay = effective.e; e.apply = true; e.phaseOnly = true;
        e.method = "effective directional phase only";
        e.fallback = rejected;
    } else e.fallback = std::string(rejected)+"; effective phase not resolved";
}

void imageMetrics(const ScanGeometry& g, Diagnostics& d) {
    double rb = 0, ra = 0, sb = 0, sa = 0;
    uint64_t nr = 0, ns = 0;
    for (auto& z : d.zones) {
        double r0 = 0, r1 = 0;
        uint64_t n = 0;
        for (int y = 0; y < g.height; ++y)
            for (int x = std::max(z.begin,margin); x < std::min(z.end,g.width-margin); ++x) {
                double a,b,c,e;
                if (paired(g,d.before,y,x,a,b) && paired(g,d.after,y,x,c,e)) {
                    r0 += (a-b)*(a-b); r1 += (c-e)*(c-e); ++n;
                }
                if (x+1 >= z.end) continue;
                for (int dir = 0; dir < 2; ++dir) {
                    const size_t i = size_t(y)*g.width+x;
                    if (support(g,dir,x,1) && std::isfinite(d.before[dir][i]) && std::isfinite(d.before[dir][i+1]) &&
                        std::isfinite(d.after[dir][i]) && std::isfinite(d.after[dir][i+1])) {
                        a = d.before[dir][i+1]-d.before[dir][i]; b = d.after[dir][i+1]-d.after[dir][i];
                        sb += a*a; sa += b*b; ++ns;
                    }
                }
            }
        z.residualBefore = n ? std::sqrt(r0/n) : nan;
        z.residualAfter = n ? std::sqrt(r1/n) : nan;
        rb += r0; ra += r1; nr += n;
    }
    d.residualBefore = nr ? std::sqrt(rb/nr) : nan; d.residualAfter = nr ? std::sqrt(ra/nr) : nan;
    d.sharpnessBefore = ns ? std::sqrt(sb/ns) : nan; d.sharpnessAfter = ns ? std::sqrt(sa/ns) : nan;
}

} // namespace

ScanGeometry ScanGeometry::uniform(int w, int h, int lines, bool bidi) {
    if (!validShape(w,h,lines)) throw std::invalid_argument("Invalid scan dimensions");
    ScanGeometry g;
    g.width = w; g.height = h; g.linesPerFrame = lines; g.bidirectional = bidi;
    g.source = bidi ? "constant velocity approximation" : "no bidirectional scan metadata";
    for (auto& d : g.dwell) d.assign(w,1);
    centers(g);
    return g;
}

ScanGeometry ScanGeometry::sampling(int w, int h, int lines, const std::vector<double>& forward, const std::vector<double>& backward) {
    ScanGeometry g = uniform(w,h,lines,false);
    if (int(forward.size()) != w || (!backward.empty() && int(backward.size()) != w)) return g;
    auto valid = [](const auto& d) { return std::all_of(d.begin(),d.end(),[](double x){return std::isfinite(x) && x >= 0;}); };
    if (!valid(forward) || !valid(backward)) return g;
    const double a = central(forward), b = backward.empty() ? a : central(backward);
    if (a <= 0 || b <= 0) return g;
    g.bidirectional = !backward.empty();
    g.centerSamples = (a+b)/2;
    g.source = "samples_per_pixel (relative to central dwell)";
    g.dwell = {forward,backward.empty()?forward:backward};
    for (auto& d : g.dwell) for (double& v : d) v /= g.centerSamples;
    centers(g);
    return g;
}

ScanGeometry ScanGeometry::sinusoidal(int w, int h, int lines, double fillTime) {
    ScanGeometry g = uniform(w,h,lines,true);
    if (!(fillTime > 0 && fillTime <= 1)) return g;
    const double fs = std::sin(pi*fillTime/2);
    for (int x = 0; x < w; ++x)
        g.dwell[0][x] = std::asin(std::clamp(-fs+2*fs*(x+1)/w,-1.0,1.0))-
                        std::asin(std::clamp(-fs+2*fs*x/w,-1.0,1.0));
    const double c = central(g.dwell[0]);
    if (!(c > 0)) return uniform(w,h,lines,true);
    for (double& v : g.dwell[0]) v /= c;
    g.dwell[1] = g.dwell[0];
    g.source = "ScanImage 4 sinusoidal (relative to central dwell)";
    centers(g);
    return g;
}

ScanCorrection::ScanCorrection(const ScanGeometry& g, const ScanEstimate& e, double reg, double cap,bool shortPhase) : g_(g) {
    active_ = g.bidirectional && e.apply;
    shortPhase_=active_&&shortPhase&&e.tau==0;
    if (!active_) return;
    if (!(reg > 0 && cap >= 1 && std::isfinite(e.delay) && e.tau >= 0 && std::isfinite(e.tau)))
        throw std::invalid_argument("Invalid scan correction");
    constexpr int radius = 8, nfreq = 128;
    for (int d = 0; d < 2; ++d) {
        const double sign = d ? -1 : 1;
        auto& ww = weights_[d]; ww.resize(g.width);
        std::vector<int> xs;
        std::vector<double> ts;
        for (int x = 0; x < g.width; ++x)
            if (g.measured(d,x)) xs.push_back(x), ts.push_back(g.center[d][x]);
        if (xs.empty()) throw std::invalid_argument("No measured scan pixels");
        for (int x : xs) {
            if(shortPhase_){
                // Sample the time-shifted position on the measured pixel grid.
                // Six Lanczos-3 taps, DC normalized; extend edges by repetition.
                const double t=g.center[d][x]+sign*e.delay;
                const size_t hi=size_t(std::lower_bound(ts.begin(),ts.end(),t)-ts.begin());
                const double pos=hi==0?0.:hi==ts.size()?double(ts.size()-1):double(hi-1)+(t-ts[hi-1])/(ts[hi]-ts[hi-1]);
                const int start=int(std::floor(pos))-2;
                std::array<double,6> k{};double sum=0;
                auto sinc=[](double a){return std::abs(a)<1e-12?1.:std::sin(pi*a)/(pi*a);};
                for(int j=0;j<6;++j){const double a=pos-start-j;k[j]=std::abs(a)<3?sinc(a)*sinc(a/3):0;sum+=k[j];}
                std::map<int,double> combined;
                for(int j=0;j<6;++j)combined[xs[size_t(std::clamp(start+j,0,int(xs.size())-1))]]+=k[j]/sum;
                double l1=0;for(const auto& v:combined)l1+=std::abs(v.second);
                if(l1>cap){const double scale=(cap-1)/(l1-1);for(auto& v:combined)v.second*=scale;combined[x]+=1-scale;}
                for(const auto& v:combined)ww[x].push_back({v.first,float(v.second)});
                continue;
            }
            std::array<double,2*radius+1> kernel{};
            kernel[radius] = 1;
            // Separate the integer and fractional parts of the shift. Include the
            // fractional resampling in the same finite frequency response, instead
            // of linearly blending adjacent pixels on a uniform time grid: the latter
            // adds a potentially large correlation to nearly white raw noise.
            const double shift = e.delay/g.dwell[d][x], integral = std::round(shift), fractional = shift-integral;
            if (e.tau > 0 || std::abs(fractional) > 1e-10) {
                kernel.fill(0);
                const double tau = e.tau/g.dwell[d][x];
                // Real finite approximation of G=H*/(|H|^2+lambda*|D|^2).
                // The pixel integration aperture is not inverted; only the PMT response.
                for (int k = 0; k <= nfreq/2; ++k) {
                    const double w = 2*pi*k/nfreq, b = w*tau;
                    const double norm = 1/(1+b*b);
                    const double denom = norm+(e.tau > 0 ? reg*4*std::pow(std::sin(w/2),2) : 0);
                    const std::complex<double> filter = std::complex<double>(norm/denom,b*norm/denom)*std::polar(1.0,w*fractional);
                    const double factor = k == 0 || k == nfreq/2 ? 1.0/nfreq : 2.0/nfreq;
                    for (int j = -radius; j <= radius; ++j)
                        kernel[j+radius] += factor*(filter.real()*std::cos(w*j)+filter.imag()*std::sin(w*j));
                }
                for (int j = -radius; j <= radius; ++j)
                    kernel[j+radius] *= 0.5+0.5*std::cos(pi*j/(radius+1));
                kernel[radius] += 1-std::accumulate(kernel.begin(),kernel.end(),0.0);
            }
            // A cap on the l1 norm also bounds the frequency gain. Mix with identity
            // if necessary, keeping DC exactly one and limiting amplification at edges.
            double l1 = 0;
            for (double v : kernel) l1 += std::abs(v);
            if (l1 > cap) {
                const double scale = (cap-1)/(l1-1);
                for (double& v : kernel) v *= scale;
                kernel[radius] += 1-scale;
            }
            std::map<int,double> combined;
            for (int j = -radius; j <= radius; ++j) {
                const double weight = kernel[j+radius];
                if (weight == 0) continue;
                const double t = g.center[d][x]+sign*(integral+j)*g.dwell[d][x];
                const size_t i = size_t(std::lower_bound(ts.begin(),ts.end(),t)-ts.begin());
                if (i == 0) combined[xs.front()] += weight;
                else if (i == ts.size()) combined[xs.back()] += weight;
                else {
                    const double f = (t-ts[i-1])/(ts[i]-ts[i-1]);
                    combined[xs[i-1]] += weight*(1-f); combined[xs[i]] += weight*f;
                }
            }
            for (const auto& v : combined) ww[x].push_back({v.first,float(v.second)});
        }
        // Output gap values are interpolation of corrected measured support, not observations.
        for (int x = 0; x < g.width; ++x) if (!g.measured(d,x)) {
            const auto it = std::lower_bound(xs.begin(),xs.end(),x);
            if (it == xs.begin()) ww[x] = ww[xs.front()];
            else if (it == xs.end()) ww[x] = ww[xs.back()];
            else {
                const int a = *std::prev(it), b = *it;
                const float f = float(x-a)/(b-a);
                for (Weight v : ww[a]) ww[x].push_back({v.x,v.w*(1-f)});
                for (Weight v : ww[b]) ww[x].push_back({v.x,v.w*f});
            }
        }
    }
}

// Keep layout preparation out of the numerical weight construction loop.
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void ScanCorrection::prepareRows(){
    if(!active_)return;
    for(int d=0;d<2;++d){
        const auto& ww=weights_[d];
        auto& groups=rowTaps_[d];groups.resize(g_.width/8);
        for(int x=0;x+8<=g_.width;x+=8){
            const size_t n=ww[x].size();
            bool contiguous=n>0;
            for(int j=1;j<8&&contiguous;++j){
                if(ww[x+j].size()!=n){contiguous=false;break;}
                for(size_t k=0;k<n;++k)if(ww[x+j][k].x!=ww[x][k].x+j){contiguous=false;break;}
            }
            if(!contiguous)continue;
            auto& group=groups[x/8];group.resize(n);
            for(size_t k=0;k<n;++k){
                group[k].x=ww[x][k].x;
                for(int j=0;j<8;++j)group[k].w[j]=ww[x+j][k].w;
            }
        }
    }
}

void ScanCorrection::row(int direction, const float* in, float* out) const {
    if (!active_) { std::copy_n(in,g_.width,out); return; }
    // The correction is a linear operator, with edge extension by the nearest measurement.
    if (in == out) {
        const std::vector<float> copy(in,in+g_.width);
        row(direction,copy.data(),out);
        return;
    }
    int x=0;
    for(;!rowTaps_[direction].empty()&&x+8<=g_.width;x+=8){
        const auto& group=rowTaps_[direction][x/8];
        if(group.empty()){
            for(int j=0;j<8;++j){float v=0;for(const auto& w:weights_[direction][x+j])v+=in[w.x]*w.w;out[x+j]=v;}
            continue;
        }
        // Independent accumulators in output-column order, visiting the same
        // taps. Auto-vectorizes to eight AVX2 lanes. Compiler FMA/reassociation
        // of the tail can round differently from the scalar reference below.
        float v[8]{};
        for(const auto& t:group)
            for(int j=0;j<8;++j)v[j]+=in[t.x+j]*t.w[j];
        std::copy_n(v,8,out+x);
    }
    for (; x < g_.width; ++x) {
        float v = 0;
        for (const Weight& w : weights_[direction][x]) v += in[w.x]*w.w;
        out[x] = v;
    }
}

void ScanCorrection::frame(int64_t ordinal, const float* in, float* out, int threads) const {
    threads = std::clamp(threads,1,g_.height);
    auto run = [&](int k) {
        for (int y = k*g_.height/threads; y < (k+1)*g_.height/threads; ++y)
            row(g_.direction(ordinal,y),in+size_t(y)*g_.width,out+size_t(y)*g_.width);
    };
    std::vector<std::thread> workers;
    for (int k = 1; k < threads; ++k) workers.emplace_back(run,k);
    run(0);
    for (auto& t : workers) t.join();
}

#ifdef NEO2P_SCAN_AVX2
__attribute__((target("avx2,fma")))
void ScanCorrection::rawSixAvx2(const RowTap* taps,const uint16_t* in,float* out,bool signedRaw,int shift,float offset){
    const __m256 off=_mm256_set1_ps(offset);
    const __m256i sh=_mm256_set1_epi32(shift);
    __m256 sum=_mm256_setzero_ps();
    // Six fixed taps; eight output columns per vector. The same raw input
    // lives in L1, no whole-frame float conversion or temporary is needed.
    for(int k=0;k<6;++k){
        const __m128i packed=_mm_loadu_si128(reinterpret_cast<const __m128i*>(in+taps[k].x));
        const __m256i values=signedRaw?_mm256_cvtepi16_epi32(packed):_mm256_srlv_epi32(_mm256_cvtepu16_epi32(packed),sh);
        const __m256 v=_mm256_sub_ps(_mm256_cvtepi32_ps(values),off);
        sum=_mm256_fmadd_ps(v,_mm256_loadu_ps(taps[k].w.data()),sum);
    }
    _mm256_storeu_ps(out,sum);
}
#endif

void ScanCorrection::rowRaw(int dir,const uint16_t* in,float* out,bool signedRaw,int shift,double offset)const{
    const auto sample=[&](int x){const auto v=in[x];return float(signedRaw?double(int(v)-(v&0x8000?65536:0))-offset:double(v>>shift)-offset);};
    auto scalar=[&](int x){float value=0;for(const auto& w:weights_[dir][x])value+=sample(w.x)*w.w;out[x]=value;};
    int x=0;
#ifdef NEO2P_SCAN_AVX2
    if(core::motion::applyShiftsSimd()&&double(float(offset))==offset&&!rowTaps_[dir].empty()){
        for(;x+8<=g_.width;x+=8){
            const auto& taps=rowTaps_[dir][x/8];
            if(taps.size()==6)rawSixAvx2(taps.data(),in,out+x,signedRaw,shift,float(offset));
            else for(int j=0;j<8;++j)scalar(x+j);
        }
    }
#endif
    for(;x<g_.width;++x)scalar(x);
}

void ScanCorrection::frameRaw(int64_t ordinal,const uint16_t* in,float* out,bool signedRaw,int shift,double offset)const{
    if(!shortPhase_)throw std::logic_error("raw fusion requires the short phase correction");
    for(int y=0;y<g_.height;++y)rowRaw(g_.direction(ordinal,y),in+size_t(y)*g_.width,out+size_t(y)*g_.width,signedRaw,shift,offset);
}

bool GeometryOverride::valid(std::string& err)const {
    if(forwardParity < -1||forwardParity>1||!std::isfinite(fillTime)||fillTime < -1||fillTime>1||
       (fillTime<0&&fillTime!=-1))return err="invalid manual scan parity or fill fraction",false;
    if(!bidirectional&&(forwardParity!=-1||fillTime!=-1||estimateFill||detectBidirectional))return err="scan-forward and scan-fill require scan-bidirectional",false;
    if(bidirectional&&explicitUnidirectional)return err="choose bidirectional or unidirectional, not both",false;
    if(estimateFill&&fillTime!=-1)return err="choose an explicit fill or auto, not both",false;
    return true;
}

bool tauEvidenceAgrees(const Estimate& noise,const Estimate& joint){
    const auto resolved=[](const Estimate& e){return e.valid&&std::isfinite(e.lo)&&std::isfinite(e.hi)&&e.lo<=e.hi;};
    return resolved(noise)&&resolved(joint)&&noise.lo<=joint.hi&&joint.lo<=noise.hi;
}

Diagnostics estimate(const ScanGeometry& g, int frames, const Reader& read, const Ordinal& ordinal,bool phaseOnly,bool afterNoise,int threads,bool reference,PhaseKernel kernel) {
    Diagnostics d;
    using Clock=std::chrono::steady_clock;
    auto secs=[](Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();};
    const int w = g.width, h = g.height, nz = zonesFor(w);
    const size_t px = size_t(w)*h;
    d.zones.resize(nz);
    for (int z = 0; z < nz; ++z) {
        auto& m = d.zones[z]; m.begin = z*w/nz; m.end = (z+1)*w/nz;
        for (int dir = 0; dir < 2; ++dir) m.dwell[dir] = averageDwell(g,dir,m.begin,m.end);
    }
    std::array<std::vector<double>,2> sums;
    std::array<std::vector<uint32_t>,2> counts;
    for (int dir = 0; dir < 2; ++dir) sums[dir].assign(px,0), counts[dir].assign(px,0);
    std::array<Noise,blocks> part;
    for (auto& p : part) p.resize(nz);
    Noise before(nz), after(nz);
    auto pass = [&](bool first, const ScanCorrection* correction) {
        std::array<std::vector<float>,2> prev;
        std::array<int,2> prevT = {-1,-1};
        std::vector<float> frame;
        for (int t = 0; t < frames; ++t) {
            const int64_t ord = ordinal ? ordinal(t) : t;
            const int slot = g.linesPerFrame & 1 ? int(ord & 1) : 0;
            const auto readStart=Clock::now();
            const bool ok=read(t,frame) && frame.size()==px;
            d.timing.read+=secs(readStart);
            if (!ok) { prevT[slot] = -1; continue; }
            if (first) {
                const auto meanStart=Clock::now();
                ++d.frames;
                for (int y = 0; y < h; ++y) {
                    const int dir = g.direction(ord,y);
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y)*w+x;
                        if (g.measured(dir,x) && std::isfinite(frame[i])) sums[dir][i] += frame[i], ++counts[dir][i];
                    }
                }
                d.timing.mean+=secs(meanStart);
            }
            if (prevT[slot] >= 0 && t-prevT[slot] <= (g.linesPerFrame & 1 ? 2 : 1)) {
                const auto noiseStart=Clock::now();
                if (first) {
                    ++d.pairs;
                    accumulateNoise(g,prev[slot],frame,ord,part[std::min(blocks-1,int(int64_t(t)*blocks/std::max(1,frames)))],nullptr);
                } else accumulateNoise(g,prev[slot],frame,ord,after,correction);
                (first?d.timing.noise:d.timing.afterNoise)+=secs(noiseStart);
                prevT[slot] = -1;
            } else {
                prev[slot].swap(frame);
                prevT[slot] = t;
            }
        }
    };
    pass(true,nullptr);
    for (int dir = 0; dir < 2; ++dir) {
        d.before[dir].resize(px,nan);
        for (size_t i = 0; i < px; ++i) if (counts[dir][i]) d.before[dir][i] = float(sums[dir][i]/counts[dir][i]);
    }
    for (const auto& p : part) merge(before,p);
    if (!g.bidirectional) d.estimate.fallback = g.source + ": correction disabled";
    else if (d.frames < 12 || w < 40 || h < 12) d.estimate.fallback = "too few frames or pixels";
    else {
        const auto noiseFitStart=Clock::now();
        d.estimate.noiseTau = noiseEstimate(g,part,before);
        d.timing.fit+=secs(noiseFitStart);
        const auto spectraStart=Clock::now();
        const auto data=phaseData(g,d.before,nz,false,threads,reference);
        d.timing.spectra+=secs(spectraStart);
        const auto fitStart=Clock::now();
        estimatePhase(data,d.estimate);
        d.timing.fit+=secs(fitStart);
        if(phaseOnly){
            auto& e=d.estimate;
            e.apply=e.effective.valid;e.phaseOnly=e.apply;e.tau=0;
            e.delay=e.apply?e.effective.value:0;
            e.method=e.apply?"effective directional phase only":"";
            e.fallback=e.apply?"phase-only requested; PMT response not established":"phase-only requested; effective phase not resolved";
        }
    }
    const auto filterStart=Clock::now();
    ScanCorrection correction(g,d.estimate,.04,3.,!reference&&kernel==PhaseKernel::Short);
    d.after = d.before;
    for (int dir = 0; dir < 2; ++dir)
        for (int y = 0; y < h; ++y) {
            const size_t i = size_t(y)*w;
            bool any = false;
            for (int x = 0; x < w; ++x) if (std::isfinite(d.before[dir][i+x])) { any = true; break; }
            if (!any) continue;
            correction.row(dir,d.before[dir].data()+i,d.after[dir].data()+i);
            for (int x = 0; x < w; ++x) if (!g.measured(dir,x)) d.after[dir][i+x] = nan;
        }
    d.timing.filter+=secs(filterStart);
    if (d.estimate.apply && afterNoise) pass(false,&correction);
    else after = before;
    for (int z = 0; z < nz; ++z)
        for (int dir = 0; dir < 2; ++dir)
            for (int k = 0; k <= kLags; ++k) {
                d.zones[z].acfBefore[dir][k] = before[z][dir][k].corr();
                d.zones[z].acfAfter[dir][k] = afterNoise?after[z][dir][k].corr():std::numeric_limits<double>::quiet_NaN();
                d.zones[z].counts[dir][k] = before[z][dir][k].n;
            }
    const auto metricsStart=Clock::now();
    imageMetrics(g,d);
    d.timing.metrics+=secs(metricsStart);
    return d;
}

GeometryProposal proposeGeometry(const ScanGeometry& geometry,const Diagnostics& means){
    GeometryProposal p;p.frames=means.frames;
    const int w=geometry.width,h=geometry.height,nz=std::min(16,std::max(1,w/48));
    if(!geometry.bidirectional||means.frames<12||w<96||h<24){p.reason="insufficient observations for directional geometry";return p;}
    auto uniform=geometry;
    for(auto& dw:uniform.dwell)for(double& v:dw)if(v>0)v=1;
    const auto spectra=phaseData(uniform,means.before,nz,true);
    struct ShapeFit{double fill=0;PhaseFit phase;};
    // Test candidate sine dwell shapes against the same cross-spectrum data;
    // do not recompute FFTs or re-read frames for each candidate.
    std::vector<std::array<double,2>> inv;
    inv.resize(41*size_t(nz));
    for(int i=0;i<=40;++i){
        auto g=ScanGeometry::sinusoidal(w,h,h,i/40.);
        for(int z=0;z<nz;++z){
            const int a=std::max(z*w/nz,margin),b=std::min((z+1)*w/nz,w-margin);
            for(int dir=0;dir<2;++dir){double sum=0;int count=0;
                for(int x=a;x<b;++x)if(uniform.measured(dir,x)){sum+=g.dwell[dir][x];++count;}
                inv[size_t(i)*nz+z][dir]=sum>0?count/sum:0;
            }
        }
    }
    auto shaped=[&](const std::vector<PhasePoint>& data,const std::vector<int>& zones,int i){auto q=data;for(size_t k=0;k<q.size();++k){const auto& s=inv[size_t(i)*nz+zones[k]];q[k].w0*=s[0];q[k].w1*=s[1];}return q;};
    auto fitShape=[&](const std::vector<PhasePoint>& data,const std::vector<int>& zones){
        ShapeFit best;
        for(int i=0;i<=40;++i){const auto f=fitPhase(shaped(data,zones,i),0);if(f.loss<best.phase.loss)best={i/40.,f};}
        return best;
    };
    const auto best=fitShape(spectra.all,spectra.allZones);
    const auto uniformFit=fitPhase(spectra.all,0);
    p.lossZero=phaseLoss(spectra.all,0,0);p.lossUniform=uniformFit.loss;p.lossSine=best.phase.loss;
    std::vector<double> phases,fills;
    for(int b=0;b<blocks;++b){
        const auto& band=spectra.part[b];
        auto f=fitShape(band,spectra.partZones[b]);
        if(f.phase.loss<.25){
            phases.push_back(f.phase.e);fills.push_back(f.fill);
            const double zero=phaseLoss(band,0,0);
            if(f.phase.e*best.phase.e>0&&f.phase.loss<.9*zero)++p.consistentBands;
        }
    }
    const auto data=shaped(spectra.all,spectra.allZones,int(std::lround(best.fill*40)));
    p.phase=phaseInterval(best.phase,false,false,phases,phaseUncertainty(data,best.phase,false)[0]);
    // Require a resolved, nonzero, repeatable phase and a real spectral loss
    // improvement, not merely a lower image RMS from smoothing noisy rows.
    if(!p.phase.valid||p.phase.lo*p.phase.hi<=0||p.consistentBands<4||!(p.lossSine<.8*p.lossZero)){
        p.reason="no significant repeatable alternating-row phase (unidirectional, aligned or low SNR)";return p;
    }
    const double half=uncertainty(fills,.025);
    p.fill={best.fill,std::max(0.,best.fill-half),std::min(1.,best.fill+half),best.phase.loss,int(fills.size()),false,""};
    // A locally flat profile cannot identify fill even if all bands hit the
    // same grid boundary. Use a conservative local profile tolerance as well.
    const double profileTol=std::max(1e-6,best.phase.loss*.05);
    for(int i=0;i<=40;++i)if(fitPhase(shaped(spectra.all,spectra.allZones,i),0).loss<=best.phase.loss+profileTol){p.fill.lo=std::min(p.fill.lo,i/40.);p.fill.hi=std::max(p.fill.hi,i/40.);}
    // A fit pinned at the upper search boundary is not evidence of a
    // resolved physical fill. In particular, weak phase curvature can drive
    // a vendor-resampled recording to this boundary despite a small CI.
    p.fill.valid=p.fill.lo>0&&p.fill.value<1&&p.fill.hi-p.fill.lo<=.35&&p.lossSine<.9*p.lossUniform;
    if(!p.fill.valid)p.fill.reason=p.fill.value>=1?"sine fill optimum is at the upper search boundary":
        "sine dwell shape is not distinguishable from constant velocity or is too uncertain";
    // Apply a trial phase-only FIR to directional means, never the recording.
    auto g=ScanGeometry::sinusoidal(w,h,geometry.linesPerFrame,best.fill);
    for(int dir=0;dir<2;++dir)for(int x=0;x<w;++x)if(!uniform.measured(dir,x))g.dwell[dir][x]=0;
    centers(g);
    ScanEstimate e;e.apply=true;e.phaseOnly=true;e.delay=best.phase.e;
    ScanCorrection correction(g,e);
    Diagnostics d;d.before=means.before;d.after=d.before;d.zones.resize(1);d.zones[0].end=w;
    for(int dir=0;dir<2;++dir)for(int y=0;y<h;++y){const size_t at=size_t(y)*w;correction.row(dir,d.before[dir].data()+at,d.after[dir].data()+at);}
    imageMetrics(g,d);p.residualBefore=d.residualBefore;p.residualAfter=d.residualAfter;
    p.bidirectional=std::isfinite(p.residualAfter)&&p.residualAfter<.99*p.residualBefore;
    if(!p.bidirectional){p.fill.valid=false;p.reason="alternating-row phase does not reduce directional RMS sufficiently";}
    else p.reason="repeatable alternating-row phase reduces directional residual; physical scanner type is not established";
    return p;
}

GeometryProposal proposeGeometry(const ScanGeometry& g,int frames,const Reader& read,const Ordinal& ordinal){
    Diagnostics d;const size_t px=size_t(g.width)*g.height;
    std::array<std::vector<double>,2> sum;std::array<std::vector<uint32_t>,2> count;
    for(int dir=0;dir<2;++dir){sum[dir].resize(px);count[dir].resize(px);}
    std::vector<float> frame;
    for(int t=0;t<frames;++t){
        if(!read(t,frame)||frame.size()!=px)continue;
        ++d.frames;const auto ord=ordinal?ordinal(t):t;
        for(int y=0;y<g.height;++y){const int dir=g.direction(ord,y);
            for(int x=0;x<g.width;++x){const size_t i=size_t(y)*g.width+x;if(g.measured(dir,x)&&std::isfinite(frame[i])){sum[dir][i]+=frame[i];++count[dir][i];}}
        }
    }
    for(int dir=0;dir<2;++dir){d.before[dir].resize(px,nan);for(size_t i=0;i<px;++i)if(count[dir][i])d.before[dir][i]=float(sum[dir][i]/count[dir][i]);}
    return proposeGeometry(g,d);
}

// Port of suite2p v1.1.0 registration/bidiphase.py (compute and shift), GPL-3.0.
// Copyright (C) 2023 Howard Hughes Medical Institute, Carsen Stringer and Marius Pachitariu.
// https://github.com/MouseLand/suite2p/blob/v1.1.0/suite2p/registration/bidiphase.py
// Average the per-row, per-frame whitened circular cross spectra, NOT the image
// average's spectrum. The mean-image variant is a separate diagnostic.
namespace {
void suiteSpectrum(int w,int h,const float* frame,RowFft& fft,std::vector<cd>& sum){
    std::vector<cf> a(w),b(w);
    for(int y=0;y<h-1;y+=2){
        fft.transform(frame+size_t(y+1)*w,a);fft.transform(frame+size_t(y)*w,b);
        for(int k=0;k<w;++k)sum[k]+=cd(a[k]/(std::abs(a[k])+1e-5f))*std::conj(cd(b[k]/(std::abs(b[k])+1e-5f)));
    }
}
int suiteShift(const std::vector<cd>& sum){
    int best=0;double peak=-std::numeric_limits<double>::infinity();
    for(int k=-10;k<=10;++k){double v=0;for(size_t j=0;j<sum.size();++j)v+=(sum[j]*std::polar(1.,2*pi*j*k/sum.size())).real();
        if(v>peak){peak=v;best=-k;}}
    return best;
}
std::pair<double,double> suiteMetrics(const ScanGeometry& g,const Diagnostics& d,int shift){
    Diagnostics v;v.before=d.before;v.after=d.before;v.zones=d.zones;
    // As in suite2p.shift: leave exposed edge columns unchanged.
    const int dir=g.direction(0,1);
    for(int y=1;y<g.height;y+=2)for(int x=0;x<g.width;++x){const int from=x-shift;
        if(from>=0&&from<g.width)v.after[dir][size_t(y)*g.width+x]=v.before[dir][size_t(y)*g.width+from];}
    imageMetrics(g,v);return {v.residualAfter,v.sharpnessAfter};
}
} // namespace
BidiBaseline suite2pBaseline(const ScanGeometry& g,const Diagnostics& d,int frames,int samples,const Reader& read){
    BidiBaseline r;const int w=g.width,h=g.height;const size_t px=size_t(w)*h;
    if(!g.bidirectional||g.linesPerFrame%2||h<2||w<22||frames<=0||samples<=0){
        r.reason="requires fixed row parity, height >= 2 and width >= 22";return r;}
    for(const auto& dw:g.dwell)if(std::any_of(dw.begin(),dw.end(),[](double x){return !(x>0);})){
        r.reason="suite2p baseline does not mask acquisition gaps";return r;}
    RowFft fft(w);std::vector<cd> sum(w);std::vector<float> buf;
    samples=std::min(samples,frames);
    for(int i=0;i<samples;++i){int t=int(int64_t(i)*frames/samples);
        if(!read(t,buf)||buf.size()!=px||!std::all_of(buf.begin(),buf.end(),[](float x){return std::isfinite(x);}))continue;
        suiteSpectrum(w,h,buf.data(),fft,sum);++r.frames;
    }
    if(!r.frames){r.reason="no valid sample frames";return r;}
    r.shift=suiteShift(sum);
    buf.resize(px);for(int y=0;y<h;++y)std::copy_n(d.before[g.direction(0,y)].data()+size_t(y)*w,w,buf.data()+size_t(y)*w);
    if(!std::all_of(buf.begin(),buf.end(),[](float x){return std::isfinite(x);})){r.reason="missing mean support";return r;}
    std::fill(sum.begin(),sum.end(),cd{});suiteSpectrum(w,h,buf.data(),fft,sum);r.meanShift=suiteShift(sum);
    auto a=suiteMetrics(g,d,r.shift),b=suiteMetrics(g,d,r.meanShift);
    r.residual=a.first;r.sharpness=a.second;r.meanResidual=b.first;r.meanSharpness=b.second;r.valid=true;return r;
}

} // namespace neo2p::scan
