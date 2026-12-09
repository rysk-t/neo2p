// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE).
#include "viewer_app.h"
#include "local_cache.h"  // localcache::tempDir: the run's temporary files
#include "run_path.h"
#include "gui_settings.h"
#include "deepcad_progress_gui.h"
#include "problem_field.h"
#include "preprocess_preview.h"
#include "preprocess_handoff.h"
#include "session.h"
#include "finite_bits.h"
#include "app_version.h"
#include "ui_language.h"
#include "text.h"

namespace {
using namespace neo2p::core;
using namespace neo2p::core::vproc;
using neo2p::core::vproc::detail::fmt;
namespace prep=neo2p::preprocess;
namespace scan=neo2p::scan;
namespace fs=std::filesystem;
using json=nlohmann::json;
constexpr ImVec4 warn{1.f,.55f,.28f,1.f};
const char* methods[]={"none","time-gaussian","time-median","xy-gaussian","xy-median","mp-hard","optimal","wiener",
    "gat-time-gaussian","gat-time-median","gat-xy-gaussian","gat-xy-median","gat-mp-hard","gat-optimal","gat-wiener","DeepCAD-RT"};
constexpr int deep=15;
const char* methodLabels[]={"None","Temporal Gaussian","Temporal median","Spatial Gaussian","Spatial median","MP-hard (low rank)","Optimal shrinkage (low rank)","Wiener","DeepCAD-RT"};
enum class RangeMode { Auto,After,Union,Manual };
enum class Comparison { SideBySide,Split,Blink,ThreeUp,Residual };
enum class Projection { Frame,Mean,Std,Max };
const char* tr(const char* en,const char* ja){return gui::pickText(gui::japaneseTooltips(),en,ja);}
void detailText(const char* id,const std::string& text){if(text.empty())return;ImGui::PushID(id);if(ImGui::SmallButton(tr("Details","詳細")))ImGui::OpenPopup("details");gui::problemFieldTip(text);if(ImGui::BeginPopup("details")){ImGui::PushTextWrapPos(ImGui::GetFontSize()*42);ImGui::TextUnformatted(text.c_str());ImGui::PopTextWrapPos();ImGui::EndPopup();}ImGui::PopID();}
std::string firstLine(const std::string& text,size_t limit=160){
    const auto n=std::min(text.find('\n'),limit);
    if(n>=text.size())return text;
    size_t k=n;while(k&&((static_cast<unsigned char>(text[k])&0xc0)==0x80))--k;
    return text.substr(0,k)+"...";
}
void tip(const char* en,const char* ja){gui::problemFieldTip(gui::pickText(gui::japaneseTooltips(),en,ja));}
bool choose(fs::path& p,const wchar_t* filter){
    wchar_t b[8192]{};OPENFILENAMEW o{};o.lStructSize=sizeof(o);o.lpstrFilter=filter;o.lpstrFile=b;o.nMaxFile=8192;o.Flags=OFN_FILEMUSTEXIST|OFN_NOCHANGEDIR;
    if(!GetOpenFileNameW(&o))return false;p=b;return true;
}
bool pathField(const char* label,fs::path& p,const wchar_t* filter,const std::string& reason={}){
    ImGui::PushID(label);auto s=p.u8string();char b[8192]{};std::snprintf(b,sizeof(b),"%s",s.c_str());
    ImGui::TextUnformatted(label);ImGui::SetNextItemWidth(-ImGui::GetFrameHeight()*1.6f);
    gui::ProblemField field(reason);bool changed=ImGui::InputText("##path",b,sizeof(b),ImGuiInputTextFlags_EnterReturnsTrue);field.finish();if(changed)p=fs::u8path(b);
    ImGui::SameLine();changed|=ImGui::SmallButton("...")&&choose(p,filter);ImGui::PopID();return changed;
}
struct DeepJob {
    std::thread thread;std::atomic<bool> cancel{false},done{false};
    bool ok=false,train=false;fs::path dir;std::string err,warning;prep::DeepCadProgressState status;std::mutex mutex;json info;
    prep::PreviewRequest req;prep::PreviewResult verified;
};
struct SeriesJob {std::thread thread;std::atomic<bool> cancel{false},done{false};std::atomic<int> progress{0};bool ok=false;int frame=0,mean=1;Projection projection=Projection::Frame;prep::PreviewSeries result;std::string err;};
struct Job {std::thread thread;std::atomic<bool> cancel{false},done{false};bool ok=false;prep::PreviewRequest req;prep::PreviewResult result;std::string err;};

class PreprocessApp {
public:
    PreprocessApp(const fs::path& p,const std::vector<std::wstring>& given){
        std::vector<std::wstring> args;std::vector<fs::path> members{p};
        for(size_t i=0;i<given.size();++i){
            if(given[i]==L"--join"&&i+1<given.size())members.push_back(given[++i]);
            else args.push_back(given[i]);
        }
        previewMemoryGiB_=guiSettings().previewMemoryGiB;onDemand_=guiSettings().previewOnDemand;
        if(const auto& st=gui::state();st.contains("line_skip_interp")&&st["line_skip_interp"].is_boolean())
            lineSkipInterp_=st["line_skip_interp"].get<bool>();
        sessionPaths_=members;
        // (handed over before: left as it is, the option off, until it is turned on here; this window starts from its own
        // defaults, which are not to replace those settings unasked)
        if(const auto h=prep::readHandoff(members);h&&!h->empty())earlierHandoff_=*h;
        if(members.size()>1)openJoined(members);else open(p);
        // Method selection creates Filters from defaults. Parse DeepCAD
        // overrides separately so neither device nor training options get lost
        // depending on where --method appears on the command line.
        int requestedMethod=method_;
        prep::DeepCadSettings requestedDeep;
        bool deepOptions=false;
        for(size_t i=0;i<args.size();++i){const auto& a=args[i];
            auto value=[&]() -> const std::wstring& {
                if(i+1>=args.size())throw std::runtime_error("Missing value for "+fs::path(a).u8string());
                return args[++i];
            };
            auto integer=[&](){const auto& v=value();size_t n=0;const auto x=std::stoi(v,&n);if(n!=v.size())throw std::runtime_error("Invalid integer for "+fs::path(a).u8string());return x;};
            auto real=[&](){const auto& v=value();size_t n=0;const auto x=std::stod(v,&n);if(n!=v.size())throw std::runtime_error("Invalid number for "+fs::path(a).u8string());return x;};
            try{
                if(a==L"--estimate")q_.scan=prep::ScanMode::Auto;
                else if(a==L"--scan-cache"){if(!joinedMembers_.empty())throw std::runtime_error("Joined preview estimates scan separately for each member; a single saved calibration is not a session preset");q_.scan=prep::ScanMode::File;}
                else if(a==L"--bidirectional")q_.geometry={true,0,0};
                else if(a==L"--unidirectional")q_.geometry.explicitUnidirectional=true;
                else if(a==L"--fill"&&i+1<args.size())q_.geometry.fillTime=std::stod(args[++i]);
                else if(a==L"--motion")q_.motion=true;
                else if(a==L"--motion-file"&&i+1<args.size()){q_.motionFile=args[++i];q_.motion=true;}
                else if(a==L"--difference")comparison_=Comparison::Residual;
                else if(a==L"--preview-buffer"){const auto v=value();if(v!=L"ram"&&v!=L"on-demand")throw std::runtime_error("Preview buffer must be ram or on-demand");onDemand_=v==L"on-demand";}
                else if(a==L"--preview-memory-gib"){previewMemoryGiB_=real();}
                else if(a==L"--denoise-scope"){if(!prep::parseFilterScope(fs::path(value()).u8string(),q_.filters.scope))throw std::runtime_error("Invalid denoise scope");}
                else if(a==L"--long")q_.kernel=scan::PhaseKernel::Long;
                else if(a==L"--start"&&i+1<args.size())q_.begin=std::stoi(args[++i]);
                else if(a==L"--count"&&i+1<args.size())q_.count=std::stoi(args[++i]);
                else if(a==L"--mean"&&i+1<args.size())average_=std::stoi(args[++i]);
                else if(a==L"--external"){q_.external=value();requestedMethod=deep;}
                else if(a==L"--deepcad-smoke"||a==L"--deepcad-smoke-infer"){smoke_=value();smokeInferOnly_=a==L"--deepcad-smoke-infer";}
                else if(a==L"--method"){
                    const auto name=fs::path(value()).u8string();
                    int k=0;while(k<=deep&&name!=methods[k]&&!(k==deep&&name=="deepcad-rt"))++k;
                    if(k>deep)throw std::runtime_error("Unknown preprocess method: "+name);
                    requestedMethod=k;
                }else if(a.rfind(L"--deepcad-",0)==0){
                    deepOptions=true;
                    if(a==L"--deepcad-device")requestedDeep.device=fs::path(value()).u8string();
                    else if(a==L"--deepcad-model")requestedDeep.model=value();
                    else if(a==L"--deepcad-checkpoint")requestedDeep.checkpoint=fs::path(value()).u8string();
                    else if(a==L"--deepcad-epochs")requestedDeep.epochs=integer();
                    else if(a==L"--deepcad-steps-per-epoch")requestedDeep.steps=integer();
                    else if(a==L"--deepcad-patch-t")requestedDeep.patchT=integer();
                    else if(a==L"--deepcad-patch-xy")requestedDeep.patchXY=integer();
                    else if(a==L"--deepcad-val-frac")requestedDeep.valFraction=real();
                    else if(a==L"--deepcad-val-batches")requestedDeep.valBatches=integer();
                    else if(a==L"--deepcad-ram-gb")requestedDeep.ramGb=real();
                    else throw std::runtime_error("Unknown DeepCAD preview option: "+fs::path(a).u8string());
                }
            }catch(const std::exception& e){if(launchError_.empty())launchError_=e.what();}
        }
        setMethod(requestedMethod);
        if(deepOptions){
            if(q_.filters.deepcad.enabled){requestedDeep.enabled=true;q_.filters.deepcad=requestedDeep;}
            else if(launchError_.empty())launchError_="DeepCAD options require --method deepcad-rt";
        }
        if(launchError_.empty())q_.filters.deepcad.valid(launchError_);
        if(launchError_.empty()&&!smoke_.empty()&&!q_.filters.deepcad.enabled)
            launchError_="DeepCAD smoke requires --method deepcad-rt";
        reset(true);
    }
    ~PreprocessApp(){
        gui::state()["line_skip_interp"]=lineSkipInterp_;
        stopSeries();result_={};
        if(deepjob_){deepjob_->cancel=true;deepjob_->thread.join();deepjob_.reset();}
        if(job_){job_->cancel=true;job_->thread.join();job_.reset();}
        for(const auto& dir:workDirs_)cleanup(dir);
    }
    void frame(float scale){
        pollDeep();poll();pollSeries();
        if(promptNeeded_){promptNeeded_=false;scanPrompt_.clear();if(q_.recording){
            scanPrompt_.begin(*q_.recording,q_.geometry.bidirectional||q_.geometry.explicitUnidirectional||q_.scan==prep::ScanMode::File);
            if(scanPrompt_.chosen())applyScanChoice();
        }}
        if(pending_&&!job_)start();
        ImGuiViewport* v=ImGui::GetMainViewport();ImGui::SetNextWindowPos(v->WorkPos);ImGui::SetNextWindowSize(v->WorkSize);
        ImGui::Begin("Advanced preprocess",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings);
        ImGui::TextUnformatted("Advanced preprocess (beta)");ImGui::SameLine(std::max(ImGui::GetCursorPosX(),ImGui::GetWindowContentRegionMax().x-gui::versionLabelSpace()-gui::ScreenshotButton::width(ImGui::GetFrameHeight())));
        gui::versionLabel();ImGui::SameLine();shot_.draw("neo2p-preprocess",ImGui::GetFrameHeight(),[](const std::string&,const std::string&){});
        ImGui::Separator();
        ImGui::BeginChild("left",ImVec2(std::min(420.f*scale,ImGui::GetContentRegionAvail().x*.40f),0),ImGuiChildFlags_Borders);
        // Reserve the same footer height regardless of status or method.
        const float footerHeight=std::min(ImGui::GetContentRegionAvail().y*.55f,ImGui::GetFrameHeightWithSpacing()*10.8f);
        ImGui::BeginChild("controls",ImVec2(0,-footerHeight),ImGuiChildFlags_None);
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x*.45f);controls();ImGui::PopItemWidth();ImGui::EndChild();
        ImGui::Separator();
        ImGui::BeginChild("actions",ImVec2(0,0),ImGuiChildFlags_None,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        footer();ImGui::EndChild();ImGui::EndChild();ImGui::SameLine();
        ImGui::BeginChild("preview",ImVec2(0,0),ImGuiChildFlags_Borders);view();ImGui::EndChild();
        if(scanPrompt_.draw())applyScanChoice();
        ImGui::End();
        smoke();
    }
private:
    void applyScanChoice(){
        q_.geometry=scanPrompt_.choice();
        q_.scan=q_.geometry.bidirectional?prep::ScanMode::Auto:prep::ScanMode::None;
        clearNative();reset();
    }
    // Native GUI smoke path: exercise exactly the same jobs as the buttons,
    // capture the actual rendered frames and quit. No fake progress/data.
    void smoke(){
        if(smoke_.empty())return;
        auto finish=[&](const std::string& msg){
            std::ofstream f(fs::path(smoke_.wstring()+L".txt"));f<<msg;f.close();gui::quit();
        };
        if(!launchError_.empty()){finish("FAIL: "+launchError_);return;}
        if(!q_.filters.deepcad.enabled){finish("FAIL: DeepCAD smoke requires --method deepcad-rt");return;}
        if(!err_.empty()&&!job_&&!deepjob_){finish("FAIL: "+err_);return;}
        if(smokePhase_==0&&ready_&&!job_){startDeep(!smokeInferOnly_);smokePhase_=smokeInferOnly_?2:1;}
        else if(smokePhase_==1&&deepjob_){
            prep::DeepCadProgressState status;{std::lock_guard<std::mutex> l(deepjob_->mutex);status=deepjob_->status;}
            if(status.epoch>0&&!smokeTrainingShot_){
                smokeTrainingShot_=true;
                gui::requestScreenshot(smoke_.wstring()+L"_training.png",[this](bool ok,const std::string& why){if(!ok)err_=why;});
            }
        }else if(smokePhase_==1&&!deepjob_&&!deepStatus_.empty()){
            if(!smokeTrainingShot_){finish("FAIL: training finished before epoch screenshot");return;}
            startDeep(false);smokePhase_=2;
        }else if(smokePhase_==2&&!deepjob_&&ready_&&!job_&&haveTexture_&&!viewJob_&&!q_.deepcadOutput.empty()){
            smokePhase_=3;
            gui::requestScreenshot(smoke_.wstring()+L"_inference.png",[this](bool ok,const std::string& why){
                std::ofstream f(fs::path(smoke_.wstring()+L".txt"));
                if(!ok)f<<"FAIL: "<<why;
                else if(q_.recording&&q_.recording->Z==1){
                    fs::path preset;std::string err;
                    if(saveCurrentSettings(preset,err))f<<"PASS: native inference and preset saved\n"<<preset.u8string();
                    else f<<"FAIL: "<<err;
                }else f<<"PASS: training and inference preview";
                f.close();gui::quit();
            });
        }
    }
    static void cleanup(const fs::path& dir){
        if(!dir.empty()){std::error_code ec;neo2p::removeRunTree(dir,ec);}
    }
    void clearNative(){verifiedFingerprint_.clear();displayDeepValid_=false;lastTrainingProblem_=lastMotionProblem_=false;q_.deepcadOutput.clear();q_.deepcadInput.clear();q_.deepcadMask.clear();q_.deepcadScan.reset();q_.deepcadSourceIdentity={};q_.deepcadMotionIdentity={};deepStatus_.clear();deepSummary_.clear();deepDetails_.clear();deepWarning_.clear();deepNoise_.clear();}
    std::string deepFitReason(const prep::DeepCadSettings& d,bool training)const{
        const bool ja=gui::japaneseTooltips();
        const auto tr=[&](const char* en,const char* jp){return gui::pickText(ja,en,jp);};
        std::string reason;
        if(!d.valid(reason)){
            if(reason.find("ram-gb")!=std::string::npos)
                return tr("Movie buffer budget (GiB) must be positive and at most 1024.","Movie buffer budget (GiB) は 0 より大きく 1024 以下にしてください。");
            if(reason=="Invalid DeepCAD training settings")return tr(
                "Check Training settings: Patch T / Patch XY (8–512), Held-out fraction (0 < fraction < 1), positive learning rate, batch/epoch/step counts and seed.",
                "Training settings を確認してください。Patch T / Patch XY は 8～512、Held-out fraction は 0 より大きく 1 未満、学習率・batch/epoch/step 数は正の値、seed も有効な値が必要です。");
            return reason;
        }
        if(d.fits(W_,H_,T_,training,reason))return {};
        if(std::min({W_,H_,T_})<8)return tr("DeepCAD needs width, height and full member length of at least 8; choose a larger recording.","DeepCAD には画像幅・高さ・記録全体のフレーム数がそれぞれ 8 以上必要です。より大きな記録を選んでください。");
        if(!training&&d.profile=="official"&&std::min({W_,H_,T_})<150)
            return tr("Profile official requires all axes ≥150. Select Profile: eval for a smaller/shorter recording.","Profile: official は全軸 150 以上が必要です。短い・小さい記録では Profile: eval を選んでください。");
        const int train=int(T_*(1-d.valFraction)),held=T_-train,need=2*d.patchT;
        const int maxT=std::min(512,8*(std::min(train,held)/16));
        const int maxXY=std::min(512,8*(std::min(W_,H_)/8));
        const double wanted=std::max(std::ceil(need/(1-d.valFraction)),std::floor((need-1)/d.valFraction)+1);
        std::string out=fmt(tr(
            "Training settings: Patch T %d needs ≥%d frames in EACH interval (≥%d frames total). With Held-out fraction %.3f the full member has train %d / held-out %d frames.",
            "Training settings: Patch T %d には train・held-out それぞれ %d frames 以上（計 %d frames 以上）が必要です。現在の Held-out fraction %.3f では記録全体の train %d / held-out %d frames です。"),
            d.patchT,need,2*need,d.valFraction,train,held);
        if(train<need||held<need){
            if(wanted<=double(INT_MAX))out+="\n"+fmt(tr("At this fraction, at least %.0f total frames are needed for the current Patch T.","現在の比率と Patch T には記録全体で約 %.0f frames 以上が必要です。"),wanted);
            if(maxT>=8)out+="\n"+fmt(tr("Try Patch T %d or smaller (multiple of 8), or adjust Held-out fraction. To keep the current patch size, choose a longer member.","Patch T を %d 以下（8 の倍数）にするか、Held-out fraction を調整してください。現在の patch サイズを維持するには長い記録を選びます。"),maxT);
            else out+="\n"+std::string(tr("Even Patch T 8 cannot fit this split. Adjust Held-out fraction or choose a longer member.","この分割では Patch T 8 も収まりません。Held-out fraction を調整するか、より長い記録を選んでください。"));
        }
        if(W_<d.patchXY||H_<d.patchXY)out+="\n"+fmt(tr("Patch XY %d exceeds image size %d x %d. Try Patch XY %d or smaller (multiple of 8).","Patch XY %d が画像の %d x %d を超えています。Patch XY を %d 以下（8 の倍数）にしてください。"),d.patchXY,W_,H_,maxXY);
        if(!training)out+="\n"+std::string(tr("For inference with an already trained model, choose Explicit model directory instead.","学習済みモデルで推論する場合は Explicit model directory を選ぶこともできます。"));
        return out;
    }
    void startDeep(bool train,bool trainAndPreview=false){
        cancelRequested_=false;
        if(!launchError_.empty()){err_=launchError_;return;}
        if(deepjob_||job_||!ready_){err_="Preview is not ready or a job is running";return;}
        if(q_.motion&&!result_.motionApplied){err_="Motion requested but not applied: "+result_.motionStatus;return;}
        if((train||trainAndPreview)&&!q_.filters.deepcad.model.empty()){err_="Training cannot overwrite an explicit model";return;}
        if(method_!=deep||!q_.filters.deepcad.enabled){err_="DeepCAD execution requires an enabled DeepCAD-RT method";return;}
        std::string why=deepFitReason(q_.filters.deepcad,train);
        if(!why.empty()||!prep::validateDeepCadDevice(q_.filters.deepcad,why)){err_=why;return;}
        try{
            err_.clear();deepjob_=std::make_unique<DeepJob>();auto* j=deepjob_.get();
            j->status.accept("DeepCAD preparing input");j->train=train;j->req=q_;j->req.external.clear();
            j->verified.scan=result_.scan;j->verified.motionApplied=result_.motionApplied;
            j->verified.sourceIdentity=result_.sourceIdentity;j->verified.motionIdentity=result_.motionIdentity;
            std::error_code ec;
            const auto base=neo2p::core::localcache::tempDir(ec);  // the local cache's _temp, else TEMP 
            if(!ec)j->dir=neo2p::createRunScratch(base,"neo2p-deepcad-preview-",112,ec);
            if(j->dir.empty())throw std::runtime_error("Cannot create DeepCAD preview work directory: "+ec.message());
            workDirs_.push_back(j->dir);
            j->thread=std::thread([j,trainAndPreview]{
                try{
                    std::string fp;
                    auto progress=[j](const std::string& s){
                        // Keep only useful human-readable progress, not individual JSON fields.
                        if(s.rfind("WARNING: temporal noise",0)==0){std::lock_guard<std::mutex> l(j->mutex);j->warning=s;}
                        else {std::lock_guard<std::mutex> l(j->mutex);j->status.accept(s);}
                    };
                    json guards;
                    if(prep::exportDeepCadPreview(j->req,j->verified,j->dir/"input.npy",j->dir/"valid.npy",fp,j->cancel,j->err,&guards)){
                        const auto* r=j->req.recording.get();
                        auto cache=r?cacheDir(*r)/"deepcad-rt"/("plane"+std::to_string(j->req.path*std::min(r->adCh,kMaxChannels)+j->req.lane)):
                            j->req.reference.parent_path()/"_cached"/"deepcad-rt"/"reference";
                        if(j->req.z!=0)cache/="z"+std::to_string(j->req.z);
                        j->ok=prep::deepCadRun(j->req.filters.deepcad,j->dir/"input.npy",j->dir/"valid.npy",fp,cache,j->dir/"output.npy",
                            j->cancel,j->err,j->info,progress,j->train,j->train||trainAndPreview);
                        j->info["motion_guard"]=guards;
                    }
                }catch(const std::exception& e){j->err=e.what();}j->done=true;
            });
        }catch(const std::exception& e){err_=e.what();deepjob_.reset();}
    }
    void pollDeep(){
        if(!deepjob_||!deepjob_->done)return;
        auto& j=*deepjob_;j.thread.join();
        deepWarning_=j.warning;
        if(j.info.is_object())verifiedFingerprint_=j.info.value("input_fingerprint",verifiedFingerprint_);
        cacheAt_=-10;
        const auto noise=j.info.is_object()?j.info.value("temporal_noise",json::object()):json::object();
        if(noise.contains("lag1")&&noise["lag1"].is_number())deepNoise_=fmt("Noise lag1: %.3f (%.3f s)",noise["lag1"].get<double>(),noise.value("elapsed_s",0.));
        else if(!noise.empty())deepNoise_="Noise lag1: unresolved";
        if(j.ok&&!j.cancel){
            if(j.train){
                deepStatus_=tr("Training complete — next: Start inference","学習完了 — 次: 推論を開始");
                const auto m=j.info.at("model_metadata");
                deepDetails_="Model: "+j.info.at("model").get<std::string>();
                if(m.contains("best_val_epoch")&&m.contains("last_val_epoch")){
                    deepSummary_=fmt("Last epoch %d · val %.6g",m.at("last_val_epoch").get<int>(),m.at("last_val_loss").get<double>());
                    deepDetails_+=fmt("\nBest epoch %d (val %.6g), last epoch %d (val %.6g)",
                        m.at("best_val_epoch").get<int>(),m.at("best_val_loss").get<double>(),m.at("last_val_epoch").get<int>(),m.at("last_val_loss").get<double>());
                }
                cleanup(j.dir);
            }else{
                stopSeries();result_={}; // release mapped output and mask before removing owned files
                for(const auto& dir:workDirs_)if(dir!=j.dir)cleanup(dir);
                workDirs_={j.dir};
                q_.external.clear();q_.deepcadInput=j.dir/"input.npy";q_.deepcadOutput=j.dir/"output.npy";
                // The preview shows the copied registered frame when motion
                // was unmeasured; only actual acquisition gaps are hidden.
                q_.deepcadMask=neo2p::runPathExists(j.dir/"acquired.npy")?j.dir/"acquired.npy":j.dir/"valid.npy";
                q_.deepcadScan=j.verified.scan;q_.deepcadMotionIdentity=j.verified.motionIdentity;q_.deepcadSourceIdentity=j.verified.sourceIdentity;
                displayDeep_=j.req.filters.deepcad;displayDeepValid_=true;
                deepStatus_=tr("Inference complete","推論完了");
                deepSummary_=j.info.value("cache_hit",false)?tr("Cached model reused","学習済みモデルを再利用"):tr("Output ready for comparison","比較用出力が準備できました");
                deepDetails_="Model: "+j.info.value("model",std::string())+"\nInput fingerprint: "+verifiedFingerprint_;reset();
            }
        }else{
            // A cooperative user cancellation is an outcome, not an error.
            // Do not hide a real child/IO failure merely because Cancel was
            // pressed just before its result arrived.
            if(j.cancel&&(j.err.empty()||j.err=="Canceled"))cancelRequested_=true;
            else err_=j.err;
            cleanup(j.dir);
        }
        deepjob_.reset();
    }
    struct MemberChoice {
        prep::ScanMode scan=prep::ScanMode::None;
        scan::GeometryOverride geometry;
        bool motion=false;
        fs::path motionFile;
    };
    void rememberMember(){
        if(joinedMembers_.empty())return;
        auto& c=memberChoices_.at(size_t(pick_));
        c={q_.scan,q_.geometry,q_.motion,q_.motionFile};
    }
    void openJoined(const std::vector<fs::path>& paths){
        handoffFor(paths);
        entries_.clear();joinedMembers_.clear();memberChoices_.clear();pick_=0;
        if(!neo2p::openSession(paths,0,joinedMembers_,err_)){joinedMembers_.clear();return;}
        for(const auto& m:joinedMembers_){auto e=m.e;e.label=m.name;entries_.push_back(std::move(e));}
        joinedIdentity_=prep::previewPresetIdentity(joinedMembers_);
        memberChoices_.resize(joinedMembers_.size());
        for(size_t i=0;i<joinedMembers_.size();++i)memberChoices_[i].motionFile=motionCacheFile(*joinedMembers_[i].r,joinedMembers_[i].e.name);
        openMember();
    }
    bool saveCurrentSettings(fs::path& file,std::string& err){
        if(joinedMembers_.empty())return prep::savePreviewPreset(q_,result_,name_,file,err);
        if(!ready_||result_.sourceIdentity!=prep::recordingIdentity(*q_.recording))return err="Member changed since preview",false;
        if(joinedIdentity_!=prep::previewPresetIdentity(joinedMembers_))return err="Session members changed since opening; reopen the session",false;
        rememberMember();
        prep::Options o;o.filters=q_.filters;o.scanKernel=q_.kernel;o.sessionPreset=true;o.sessionMotionMeasure=sessionMotionMeasure_;
        for(size_t i=0;i<joinedMembers_.size();++i){
            const auto& c=memberChoices_[i];const bool enable=c.scan==prep::ScanMode::Auto;
            if(c.scan==prep::ScanMode::File)return err="Joined settings cannot freeze a single member calibration",false;
            auto g=enable?c.geometry:scan::GeometryOverride{};
            o.memberScan.push_back(g);o.memberScanEnabled.push_back(enable);
            o.scanChoiceSource.push_back(!enable?"off":ViewScan::hasMetadata(*joinedMembers_[i].r)?"metadata":g.detectBidirectional?"image":"user");
        }
        return prep::saveSessionPreviewPreset(joinedMembers_,o,file,err);
    }
    // Another recording opened in this window: the handing over is for it (the earlier recording's is left as it was)
    // (also the same recording opened again: its settings start again from the defaults, so the option goes off and what
    // was handed over stays, as an earlier handing over)
    void handoffFor(const std::vector<fs::path>& paths){
        if(!handedOff_.empty())earlierHandoff_=handedOff_;
        useForExtraction_=false;handedOff_.clear();
        if(paths==sessionPaths_)return;
        sessionPaths_=paths;earlierHandoff_.clear();
        if(const auto h=prep::readHandoff(paths);h&&!h->empty())earlierHandoff_=*h;
    }
    void open(const fs::path& path){
        handoffFor({path});
        joinedMembers_.clear();memberChoices_.clear();sessionMotionMeasure_=true;
        if(job_)job_->cancel=true;
        stopSeries();entries_.clear();clearNative();q_={};result_={};ready_=pending_=false;pick_=0;T_=W_=H_=0;err_.clear();launchError_.clear();saved_.clear();method_=0;if(!rangeExplicit_)rangeMode_=RangeMode::Union;rx_=ry_=-1;
        scanPrompt_.clear();promptNeeded_=true;
        std::string why;std::error_code ec;
        if(!fs::exists(path,ec)){err_="Recording / reference path does not exist";return;}
        if(path.extension()!=L".npy"&&openRecording(path,entries_,pick_,why)&&!entries_[size_t(pick_)].mosaic){
            // A recording folder with one Config is one session member. Offer
            // members in the same container just as the extraction window does.
            if(entries_.size()==1&&!entries_[0].configs.empty()){
                fs::path member,container;std::string ignored;
                if(s2pview::memberPath(path,member,container,ignored)&&container!=entries_[0].folder){
                    for(const auto& f:s2pview::findRecordings(container,1)){
                        std::error_code ec;if(fs::equivalent(f.path,member,ec))continue;
                        std::vector<Entry> list;int k=0;
                        if(openRecording(f.path,list,k,ignored)&&!list[size_t(k)].mosaic){
                            auto e=std::move(list[size_t(k)]);e.label=f.name+" / "+e.label;entries_.push_back(std::move(e));
                        }
                    }
                }
            }
            openMember();if(T_>0)return;why=err_;
        }
        // Float TIFF/NPY references are useful for comparison with precomputed
        // external denoisers, including a cropped/motion-corrected benchmark.
        entries_.clear();prep::ExternalMovie ext;
        try{if(ext.open(path,err_)){q_.reference=path;W_=ext.W;H_=ext.H;T_=ext.T;name_=path.filename().u8string();q_.count=defaultCount();err_.clear();reset(true);return;}}
        catch(const std::exception& e){err_=e.what();}
        if(err_.empty())err_=why;
    }
    void openMember(){
        const bool joined=!joinedMembers_.empty();
        auto r=joined?joinedMembers_[size_t(pick_)].r:std::make_shared<Recording>();const auto& e=entries_[size_t(pick_)];
        const auto filters=q_.filters;const auto kernel=q_.kernel;const int method=method_;
        clearNative();q_={};T_=W_=H_=0;method_=0;ready_=false;saved_.clear();err_.clear();launchError_.clear();rx_=ry_=-1;promptNeeded_=true;
        if(e.mosaic||(!joined&&!openEntry(*r,e,err_))){if(err_.empty())err_="Mosaics not supported";reset(true);return;}
        if(!joined){  // the recording opened (also one of several in a folder), named as Signal extraction names it
            const fs::path named=!e.configs.empty()?e.configs.front():!e.tiffs.empty()?e.tiffs.front():r->firstFile();
            if(!named.empty()&&(sessionPaths_.size()!=1||named!=sessionPaths_.front()))handoffFor({named});
        }
        if(joined){q_.filters=filters;q_.kernel=kernel;method_=method;}
        if(!rangeExplicit_)rangeMode_=method_==0?RangeMode::Union:RangeMode::After;
        q_.recording=r;W_=r->W;H_=r->H;T_=r->T;name_=e.name;
        q_.count=defaultCount();
        q_.scanFile=cachedOrBeside(*r,e.name+"_scan_calibration.json");q_.motionFile=motionCacheFile(*r,e.name);
        if(joined){auto& c=memberChoices_[size_t(pick_)];q_.scan=c.scan;q_.geometry=c.geometry;q_.motion=c.motion;q_.motionFile=c.motionFile;}
        reset(true);
    }
    int defaultCount()const{
        if(onDemand_)return std::min(T_,200);
        return std::min(T_,int(std::clamp((uint64_t(1024)<<20)/(uint64_t(W_)*H_*16),uint64_t(1),uint64_t(200))));
    }
    void clamp(){q_.begin=std::clamp(q_.begin,0,std::max(0,T_-1));q_.count=std::clamp(q_.count,1,std::max(1,T_-q_.begin));average_=std::clamp(average_,1,std::max(1,std::min(q_.count,T_-q_.begin)));}
    void stopSeries(){
        for(auto* j:{&viewJob_,&traceJob_})if(*j)(*j)->cancel=true;
        for(auto* j:{&viewJob_,&traceJob_})if(*j){(*j)->thread.join();j->reset();}
        viewJobStart_=0;
        traceBefore_.clear();traceAfter_.clear();traceBeforeCount_.clear();traceAfterCount_.clear();xs_.clear();traceDifference_.clear();
    }
    // Keep the absolute selected frame when rebuilding the same recording.
    // A different recording starts at Begin; editing the range clamps only
    // if the previous frame is outside the new interval.
    void reset(bool newRecording=false){stopSeries();cancelRequested_=false;traceCanceled_=false;q_.memoryGiB=previewMemoryGiB_;q_.buffer=onDemand_?prep::PreviewBuffer::OnDemand:prep::PreviewBuffer::RAM;clamp();if(job_)job_->cancel=true;pending_=T_>0;ready_=false;haveTexture_=false;viewCanceled_=false;displayBefore_.clear();displayAfter_.clear();result_={};
        if(newRecording)frameAbsolute_=q_.begin;
        frameAbsolute_=std::clamp(frameAbsolute_,q_.begin,q_.begin+q_.count-1);frame_=frameAbsolute_-q_.begin;
        playing_=false;dirty_=true;roiDirty_=true;saved_.clear();}
    void start(){
        pending_=false;err_.clear();job_=std::make_unique<Job>();Job* j=job_.get();j->req=q_;
        if(!q_.deepcadOutput.empty()&&displayDeepValid_)j->req.filters.deepcad=displayDeep_;
        j->thread=std::thread([j]{j->ok=prep::preview(j->req,j->result,j->cancel,j->err);j->done=true;});
    }
    void poll(){if(!job_||!job_->done)return;job_->thread.join();if(!job_->cancel){
        if(job_->ok){result_=std::move(job_->result);ready_=true;
            frame_=std::clamp(frameAbsolute_-result_.begin,0,std::max(0,result_.count()-1));frameAbsolute_=result_.begin+frame_;dirty_=roiDirty_=true;}
        else err_=job_->err;
        }job_.reset();}
    void setMethod(int k,bool keepGat=false){
        const bool gat=(k>=8&&k<deep)||(keepGat&&q_.filters.gat&&k>0&&k<8);
        method_=k>=8&&k<deep?k-7:k;
        std::string name=method_==deep?"deepcad-rt":methods[method_];
        if(gat)name="gat-"+name;
        std::string e;prep::setDenoiseMethod(q_.filters,name,e);
        if(!rangeExplicit_)rangeMode_=method_==0?RangeMode::Union:RangeMode::After;
    }
    const char* methodLabel()const{return methodLabels[method_==deep?8:method_];}
    void methodBox(bool& changed){
        if(ImGui::BeginCombo("Method",methodLabel(),ImGuiComboFlags_HeightLargest)){
            auto item=[&](int k,const char* description,const char* jp){
                const bool restricted=k==deep&&!prep::deepCadAvailableInBuild;
                ImGui::BeginDisabled(restricted);
                if(ImGui::Selectable(methodLabels[k==deep?8:k],method_==k)&&method_!=k){setMethod(k,true);changed=true;}
                ImGui::EndDisabled();
                if(restricted)disabledReasonTip(tr(prep::deepCadBuildReason,"研究室内の版でのみ使える"));
                else tip(description,jp);
            };
            item(0,"No additional denoising","追加のデノイズなし");
            ImGui::SeparatorText(tr("Deep learning","深層学習"));
            item(deep,"Train/reuse a DeepCAD-RT model on each member/lane.","記録・lane ごとに DeepCAD-RT モデルを学習・再利用。");
            ImGui::SeparatorText(tr("Temporal","時間"));
            item(1,"Weighted temporal smoothing.","時間方向の重み付き平滑化。");
            item(2,"Robust temporal median.","時間方向の中央値。");
            ImGui::SeparatorText(tr("Spatial","空間"));
            item(3,"Gaussian smoothing in XY.","XY のガウシアン平滑化。");
            item(4,"Median in an XY window.","XY 窓の中央値。");
            ImGui::SeparatorText(tr("Low rank / spectral","低ランク・スペクトル"));
            item(5,"Marchenko–Pastur hard threshold.","Marchenko–Pastur のハード閾値。");
            item(6,"Optimal singular-value shrinkage.","特異値の最適縮小。");
            item(7,"Wiener filter.","Wiener フィルタ。");
            ImGui::EndCombo();
        }
        if(method_>0&&method_<deep){
            changed|=ImGui::Checkbox(tr("GAT (variance stabilization)","GAT (分散安定化)"),&q_.filters.gat);
            tip("Use generalized Anscombe transform before the selected filter and invert afterwards.","選んだフィルタ前に一般化 Anscombe 変換、後に逆変換。");
        }
    }
    static std::string motionStatusText(const std::string& status){
        if(!gui::japaneseTooltips())return status;
        if(status=="No motion table")return u8"揺れ補正表がありません";
        if(status=="Motion table changed during preview")return u8"プレビュー中に揺れ補正表が変わりました";
        if(status=="Motion table dimensions/plane/lane differ")return u8"揺れ補正表の寸法・plane・lane が一致しません";
        if(status=="Motion table scan fingerprint differs")return u8"揺れ補正表の走査補正指紋が一致しません";
        if(status=="Motion table matches scan fingerprint")return u8"揺れ補正表の走査補正指紋は一致しています";
        return std::string(u8"揺れ補正表を読み込めません: ")+status;
    }
    static const char* motionRemedy(){
        return gui::pickText(gui::japaneseTooltips(),
            "Turn off Apply existing table, or in Signal Extraction select the current scan correction and Registration: Measure, then Run to rebuild the motion table. Use the matching table and scan calibration here.",
            "Apply existing table を外すか、Signal Extraction で現在の走査補正と Registration: Measure（測り直す）を選んで Run し、揺れ補正表を作り直してください。ここでは一致する表と走査校正を使います。");
    }
    static void disabledReasonTip(const std::string& why){
        gui::problemFieldTip(why);
    }
    std::string explicitModelReason(const prep::DeepCadSettings& d)const{
        if(d.model.empty())return {};
        const auto reason=[&](const char* en,const char* jp){return std::string(gui::pickText(gui::japaneseTooltips(),en,jp));};
        const auto fix=reason(" Select a valid model directory / checkpoint or Use recording cache.",
            " 有効なモデルと重みを選ぶか Use recording cache を押してください。");
        try{
            auto path=neo2p::ioPath(d.model,32);
            if(path.filename()=="meta.json"||path.filename()=="weights.pt"||path.filename()=="weights_best.pt")path=path.parent_path();
            if(!fs::is_regular_file(path/(d.checkpoint=="best"?"weights_best.pt":"weights.pt")))
                return reason("Explicit model: selected checkpoint is missing.","明示モデル: 選択した重みがありません。")+fix;
            std::ifstream in(path/"meta.json");json j;in>>j;
            const float mean=j.at("input_mean").get<float>(),sd=j.at("input_std").get<float>();
            if(!std::isfinite(mean)||!std::isfinite(sd)||sd<=0)return reason("Explicit model: invalid input normalization.","明示モデル: 入力の正規化情報が不正です。")+fix;
        }catch(const std::exception&){return reason("Explicit model: cannot read valid meta.json.","明示モデル: 有効な meta.json を読み込めません。")+fix;}
        if(err_.find("weights")!=std::string::npos||err_.find("model metadata")!=std::string::npos||err_.find("bad normalization")!=std::string::npos)
            return reason("Explicit model could not be used: ","明示モデルを使用できません: ")+err_+fix;
        return {};
    }
    void controls(){
        ImGui::BeginDisabled(bool(deepjob_));
        if(ImGui::Button("Open recording / reference...",ImVec2(-1,0))){fs::path p;if(choose(p,L"Recording or movie\0*.tif;*.tiff;*.npy;*.nd2;*.dcimg;*.dat;Config_*.txt\0All files\0*.*\0"))open(p);}
        tip("Open a recording, or an external reference (single-lane TYX TIFF/NPY).", "記録、または外部で処理した比較元の動画 (TYX、TIFF/NPY) を開く。");
        if(T_<=0){ImGui::EndDisabled();return;}
        bool changed=false,settingsChanged=false;const auto* r=q_.recording.get();
        ImGui::SeparatorText("Recording / range");
        if(entries_.size()>1&&ImGui::BeginCombo("Member",entries_[size_t(pick_)].label.c_str())){
            for(int i=0;i<int(entries_.size());++i)if(!entries_[size_t(i)].mosaic&&ImGui::Selectable(entries_[size_t(i)].label.c_str(),pick_==i)&&pick_!=i){rememberMember();pick_=i;openMember();}
            ImGui::EndCombo();r=q_.recording.get();if(T_<=0){ImGui::EndDisabled();return;}
        }
        if(!joinedMembers_.empty())ImGui::TextWrapped(gui::pickText(gui::japaneseTooltips(),
            "Joined session: member %d / %zu. Scan and preview motion choices are per member; filter / DeepCAD settings are shared.",
            "連結セッション: member %d / %zu。走査とプレビュー揺れ補正は記録ごと、フィルタ・DeepCAD 設定は共通です。"),pick_+1,joinedMembers_.size());
        ImGui::TextWrapped("%s",name_.c_str());
        if(r&&r->scaleKnown&&r->cfg.step[1]>0&&r->cfg.step[2]>0)
            ImGui::TextDisabled("%d x %d px (%.2f x %.2f \xC2\xB5m/px)  |  %d frames",W_,H_,r->cfg.step[1],r->cfg.step[2],T_);
        else ImGui::TextDisabled("%d x %d px  |  %d frames",W_,H_,T_);
        if(r){
            if(r->Z>1)changed|=ImGui::SliderInt("Z",&q_.z,0,r->Z-1);
            if(r->planes>1&&ImGui::SliderInt("Path",&q_.path,0,r->planes-1)){q_.lane=0;changed=true;}
            if(r->adCh>1)changed|=ImGui::SliderInt("Lane",&q_.lane,0,std::min(r->adCh,r->C-q_.path*r->adCh)-1);
        }
        bool rangeChanged=ImGui::InputInt("Begin (0-based)",&q_.begin,1,64);
        prep::PreviewMemoryPlan memory;std::string why;
        const bool fits=(onDemand_?prep::previewDemandMemoryPlan:prep::previewMemoryPlan)(W_,H_,T_,std::clamp(q_.begin,0,T_-1),std::max(1,q_.count),q_.filters,previewMemoryGiB_,memory,why);
        const std::string memoryReason=(!fits&&memory.requiredGiB>0)?(gui::japaneseTooltips()?fmt(
            onDemand_?"フィルタの前後範囲に %.3f GiB 必要です。時間窓を小さくするかメモリ上限を上げてください。":"%.3f GiB 必要です。Frames を %d 以下に減らすか On-demand を選び、またはメモリ上限を上げてください。",
            memory.requiredGiB,memory.maxFrames):why+(onDemand_?"":" Select On-demand to preview the entire recording.")):"";
        int buffer=onDemand_?0:1;
        gui::ProblemField bufferField(memoryReason);
        const char* buffers[]={"On-demand","RAM"};
        if(ImGui::Combo(gui::pickText(gui::japaneseTooltips(),"Preview buffer","プレビュー方式"),&buffer,buffers,2)){
            onDemand_=buffer==0;rangeChanged=true;std::string why;if(!saveGuiPreviewOnDemand(onDemand_,why))err_=why;
        }
        bufferField.finish();
        if(memoryReason.empty())tip("On-demand (default): read and filter only displayed frames and necessary neighbors, with an LRU. RAM: materialize the selected range for faster playback.", "On-demand（既定）: 表示フレームと必要な前後だけを読込・処理し、LRU で保持。RAM: 選択範囲全体を確保し高速再生。");
        gui::ProblemField framesField(memoryReason);
        rangeChanged|=ImGui::InputInt("Frames",&q_.count,1,32);framesField.finish();
        if(memoryReason.empty())tip("On-demand may select the entire recording. RAM is limited by the image size, context and budget. The ROI trace reads the full displayed range in the background.", "On-demand では記録全体を選択可能。RAM は画像寸法・前後範囲・予算で制限。ROI 時系列は表示範囲全体をバックグラウンドで計算します。");
        if(!memoryReason.empty()&&!lastMemoryProblem_)ImGui::SetNextItemOpen(true,ImGuiCond_Always);
        lastMemoryProblem_=!memoryReason.empty();
        if(ImGui::TreeNode(tr("Preview memory","プレビューメモリ"))){
        ImGui::TextUnformatted(tr("Host preview budget (GiB)","ホストプレビュー予算 (GiB)"));
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x*.86f);
        gui::ProblemField budgetField(memoryReason);
        if(ImGui::InputDouble("##preview-memory",&previewMemoryGiB_,.5,1.,"%.1f")){
            previewMemoryGiB_=std::isfinite(previewMemoryGiB_)?std::clamp(previewMemoryGiB_,1.,8.):4.;rangeChanged=true;
        }
        if(ImGui::IsItemDeactivatedAfterEdit()){std::string why;if(!saveGuiPreviewMemory(previewMemoryGiB_,why))err_=why;}
        budgetField.finish();
        if(memoryReason.empty())tip("Host frame cache / RAM arrays and temporal/LLR context, default 4 GiB, 1–8 GiB. Child DeepCAD and OS file cache are separate.", "ホスト側フレームキャッシュ・RAM 配列と時間/LLR の前後範囲の上限（既定 4 GiB、1～8 GiB）。DeepCAD 子と OS キャッシュは別です。");
#ifdef _WIN32
        MEMORYSTATUSEX mem{};mem.dwLength=sizeof(mem);
        if(GlobalMemoryStatusEx(&mem)&&double(mem.ullAvailPhys)<previewMemoryGiB_*double(uint64_t(1)<<30))
            ImGui::TextColored(warn,gui::pickText(gui::japaneseTooltips(),"Warning: budget exceeds available physical RAM (%.1f GiB).","警告: 空き物理メモリ %.1f GiB を超えています。"),double(mem.ullAvailPhys)/double(uint64_t(1)<<30));
#endif
        ImGui::TreePop();}
        if(memory.maxFrames||memory.requiredGiB>0)ImGui::TextColored(fits?ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled):warn,
            gui::pickText(gui::japaneseTooltips(),"Preview %.3f / %.1f GiB; up to %d frames","必要 %.3f / 上限 %.1f GiB・目安 %d frames"),memory.requiredGiB,previewMemoryGiB_,memory.maxFrames);
        ImGui::SeparatorText("1. Scan phase");ImGui::BeginDisabled(!r);
        scanPrompt_.settings();
        const char* sm[]={"Off","Estimate","Load calibration"};int s=int(q_.scan);
        if(ImGui::Combo("Mode##scan",&s,sm,joinedMembers_.empty()?3:2)){q_.scan=prep::ScanMode(s);changed=true;}
        tip("Estimate phase from the selected preview window, or load a matching cached calibration.", "プレビュー範囲から位相を推定するか、一致する校正ファイルを読み込む。");
        if(!joinedMembers_.empty()){
            if(ImGui::SmallButton(gui::pickText(gui::japaneseTooltips(),"Estimate all members","全 member を推定"))){
                for(auto& c:memberChoices_){c.scan=prep::ScanMode::Auto;c.geometry={};c.geometry.bidirectional=c.geometry.detectBidirectional=true;}
                q_.scan=prep::ScanMode::Auto;q_.geometry=memberChoices_[size_t(pick_)].geometry;s=int(q_.scan);changed=true;
            }
            ImGui::TextDisabled("%s",tr("Run re-estimates each member","Run は各 member を再推定"));
            tip("Each member has its own Off/Estimate setting; one preview calibration is not used for the session.","Off/Estimate は記録ごと。一つのプレビュー校正を全記録に使いません。");
        }
        if(s==2)changed|=pathField("Calibration",q_.scanFile,L"JSON\0*.json\0");
        if(s==1){
            bool metadata=r&&ViewScan::hasMetadata(*r);
            if(metadata)ImGui::TextDisabled("Geometry: recording metadata");
            else{
                if(ImGui::Checkbox("Assume bidirectional",&q_.geometry.bidirectional)){
                    q_.geometry.detectBidirectional=false;q_.geometry.estimateFill=false;
                    q_.geometry.explicitUnidirectional=!q_.geometry.bidirectional;
                    if(!q_.geometry.bidirectional)q_.geometry.forwardParity=-1,q_.geometry.fillTime=-1;
                    changed=true;
                }
                if(q_.geometry.bidirectional){
                    auto& g=q_.geometry;
                    // -1 is an actual "no manual override" value. Displaying
                    // a member must not change the geometry to uniform dwell.
                    const bool autoDirection=g.detectBidirectional;
                    if(autoDirection){
                        if(ImGui::RadioButton("Auto forward",g.forwardParity<0)){g.forwardParity=-1;changed=true;}
                        ImGui::SameLine();
                    }
                    const int parity=autoDirection?g.forwardParity:std::max(0,g.forwardParity);
                    if(ImGui::RadioButton("Even forward",parity==0)){g.forwardParity=0;changed=true;}ImGui::SameLine();
                    if(ImGui::RadioButton("Odd",parity==1)){g.forwardParity=1;changed=true;}
                    bool autoFill=g.estimateFill||(autoDirection&&g.fillTime<0);
                    if(autoDirection||g.estimateFill){
                        if(ImGui::Checkbox("Automatic fill",&autoFill)){
                            g.fillTime=autoFill?-1.:0.;g.estimateFill=autoFill&&!autoDirection;changed=true;
                        }
                    }
                    if(autoFill)ImGui::TextDisabled("%s",tr("Fill: estimated from image","Fill: 画像から推定"));
                    else{
                        double fill=std::max(0.,g.fillTime);
                        if(ImGui::InputDouble("Fill (0 = uniform)",&fill,0,0,"%.3f")){
                            if(std::isfinite(fill)){g.fillTime=std::clamp(fill,0.,1.);g.estimateFill=false;changed=true;}
                        }
                    }
                }
            }
            int k=int(q_.kernel);const char* kernels[]={"Short","Long"};if(ImGui::Combo("Kernel",&k,kernels,2)){q_.kernel=scan::PhaseKernel(k);changed=true;}
        }
        if(ready_&&result_.scan&&ImGui::TreeNode(tr("Scan calibration details","走査校正の詳細"))){scanInfo(changed);ImGui::TreePop();}
        ImGui::EndDisabled();
        ImGui::SeparatorText("2. Motion correction");ImGui::BeginDisabled(!r);
        const auto motionReason=q_.motion&&ready_&&!result_.motionApplied?motionStatusText(result_.motionStatus)+"\n"+motionRemedy():std::string();
        gui::ProblemField motionField(motionReason);
        changed|=ImGui::Checkbox("Apply existing table",&q_.motion);motionField.finish();
        if(motionReason.empty())tip("The viewer measures motion tables. Only a table with matching dimensions and scan fingerprint is applied.", "揺れ補正の計測はビューアで行う。サイズと走査指紋の一致する表だけ使う。");
        if(ready_&&r){
            ImGui::PushStyleColor(ImGuiCol_Text,q_.motion&&!result_.motionCompatible?warn:ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("%s",motionStatusText(result_.motionStatus).c_str());ImGui::PopStyleColor();
        }
        if(r){
            if(!motionReason.empty()){if(!lastMotionProblem_)ImGui::SetNextItemOpen(true,ImGuiCond_Always);ImGui::PushStyleColor(ImGuiCol_Text,gui::problemColor);}
            lastMotionProblem_=!motionReason.empty();
            const bool open=ImGui::TreeNode("Motion file");
            if(!motionReason.empty()){ImGui::PopStyleColor();gui::problemFieldTip(motionReason);}
            if(open){changed|=pathField("Table",q_.motionFile,L"JSON\0*.json\0",motionReason);ImGui::TreePop();}
        }
        ImGui::EndDisabled();
        ImGui::SeparatorText("3. Denoise / filter");methodBox(changed);
        // Method remains outside: a public build must allow leaving DeepCAD.
        const bool publicDeepCad=method_==deep&&!prep::deepCadAvailableInBuild;
        if(publicDeepCad){
            ImGui::TextWrapped("%s",tr(prep::deepCadBuildReason,"研究室内の版でのみ使える"));
            const ImVec4 grey=ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
            ImGui::PushStyleColor(ImGuiCol_Text,grey);
            ImGui::PushStyleColor(ImGuiCol_CheckMark,grey);
            ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha,.35f);
        }
        // One uninterrupted scope includes paths, training, external movie and
        // both usage checkboxes. Nested sections cannot re-enable its widgets.
        ImGui::BeginDisabled(publicDeepCad);
        if(method_==deep){
            auto& d=q_.filters.deepcad;const bool available=!prep::deepCadExe().empty();
            if(!available&&!publicDeepCad){
                ImGui::PushStyleColor(ImGuiCol_Text,warn);
                ImGui::TextUnformatted(tr("DeepCAD child unavailable","DeepCAD 子が見つかりません"));
                ImGui::PopStyleColor();
            }
            else if(available)ImGui::TextDisabled("DeepCAD subprocess; one member / lane");
            const auto policy=prep::deepCadCpuPolicy();
            const bool ja=gui::japaneseTooltips();
            const auto denied=policy.error.empty()?policy.cpuDenied():policy.error;
            const auto tooltip=ja?std::string(u8"CPU を許可するには neo2p_deepcad.exe と同じフォルダの neo2p_deepcad.yaml に allow_cpu: true を設定します。CPU 学習は非常に遅くなります。\n")+denied:denied;
            std::string deviceError;const bool deviceOk=policy.permits(d.device,deviceError);
            std::string deviceReason;
            if(!available)deviceReason=gui::pickText(ja,"DeepCAD executable was not found. Install the companion package.","DeepCAD の実行ファイルが見つかりません。コンパニオンを配置してください。");
            else if(!deviceOk)deviceReason=std::string(gui::pickText(ja,"Device unavailable: ","実行装置を利用できません: "))+deviceError+"\n"+tooltip;
            else if(d.device=="cuda"&&(err_.find("CUDA")!=std::string::npos||err_.find("cuda")!=std::string::npos))
                deviceReason=std::string(gui::pickText(ja,"CUDA job failed; check the GPU and driver: ","CUDA 実行エラー: GPU とドライバを確認してください。"))+err_;
            ImGui::BeginDisabled(!available);
            gui::ProblemField deviceField(publicDeepCad?std::string():deviceReason);
            const bool deviceCombo=ImGui::BeginCombo(gui::pickText(ja,"Device","実行装置"),d.device=="cpu"?"CPU":"CUDA");
            deviceField.finish();
            if(deviceCombo){
                if(ImGui::Selectable("CUDA",d.device=="cuda")){d.device="cuda";settingsChanged=true;}
                ImGui::BeginDisabled(!policy.allowCpu);
                if(ImGui::Selectable("CPU",d.device=="cpu")){d.device="cpu";settingsChanged=true;}
                if(!policy.allowCpu&&ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("%s",tooltip.c_str());
                ImGui::EndDisabled();
                ImGui::EndCombo();
            }
            if(!policy.allowCpu)ImGui::TextDisabled("%s",gui::pickText(ja,"CPU disabled (YAML opt-in)","CPU は無効（YAML で許可）"));
            if(!policy.allowCpu&&ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("%s",tooltip.c_str());
            if(d.device=="cpu"&&!publicDeepCad)ImGui::TextColored(warn,"%s",tr("CPU training can be very slow","CPU 学習は非常に遅い場合があります"));
            if(d.device=="cpu"||!deviceOk)gui::problemFieldTip(deviceReason.empty()?prep::deepCadCpuWarning():deviceReason);
            int profile=d.profile=="official"?1:0;const char* profiles[]={"eval (default)","official (150 / 0.6)"};
            if(ImGui::Combo("Profile",&profile,profiles,2)){d.profile=profile?"official":"eval";settingsChanged=true;}
            int checkpoint=d.checkpoint=="best"?1:0;const char* checkpoints[]={"last (default)","best validation"};
            if(ImGui::Combo(gui::pickText(gui::japaneseTooltips(),"Checkpoint","使用する重み"),&checkpoint,checkpoints,2)){d.checkpoint=checkpoint?"best":"last";settingsChanged=true;}
            tip("Last epoch (default) or lowest held-out loss. Older models may have only last.","最終 epoch（既定）または検証損失最小の重み。旧モデルには最終のみの場合があります。");
            const auto modelReason=publicDeepCad?std::string():explicitModelReason(d);
            settingsChanged|=pathField("Explicit model directory (optional)",d.model,L"Model metadata\0meta.json\0Weights\0weights*.pt\0",modelReason);
            if(d.model.filename()=="weights_best.pt"){d.checkpoint="best";d.model=fs::absolute(d.model).parent_path();}
            else if(d.model.filename()=="meta.json"||d.model.filename()=="weights.pt")d.model=fs::absolute(d.model).parent_path();
            if(ImGui::SmallButton("Use recording cache")){d.model.clear();settingsChanged=true;}
            ImGui::TextUnformatted(tr("DeepCAD child budget (GiB)","DeepCAD 子予算 (GiB)"));
            settingsChanged|=ImGui::InputDouble("##child-budget",&d.ramGb,0,0,"%.3f");
            tip("Bounds host movie/patch buffers, not LibTorch or system file cache.", "動画とパッチの RAM バッファの目安 (LibTorch と OS のキャッシュを除く)。");
            const auto trainReason=deepFitReason(d,true);
            const bool valValid=std::isfinite(d.valFraction)&&d.valFraction>0&&d.valFraction<1;
            const int trainFrames=valValid?int(T_*(1-d.valFraction)):0;
            const bool badSplit=valValid&&d.patchT>=8&&d.patchT<=512&&(trainFrames<2*d.patchT||T_-trainFrames<2*d.patchT);
            const bool badT=d.patchT<8||d.patchT>512||badSplit,badXY=d.patchXY<8||d.patchXY>512||d.patchXY>std::min(W_,H_);
            const bool trainingProblem=!publicDeepCad&&d.model.empty()&&!trainReason.empty();
            if(publicDeepCad)ImGui::SetNextItemOpen(true,ImGuiCond_Always);
            if(trainingProblem){ImGui::PushStyleColor(ImGuiCol_Text,gui::problemColor);if(!lastTrainingProblem_)ImGui::SetNextItemOpen(true,ImGuiCond_Always);}
            lastTrainingProblem_=trainingProblem;
            const bool trainingTree=ImGui::TreeNode("Training settings");
            if(trainingProblem){ImGui::PopStyleColor();gui::problemFieldTip(trainReason);}
            if(trainingTree){
                const int maxT=valValid?std::min(512,8*(std::min(trainFrames,T_-trainFrames)/16)):0;
                const int maxXY=std::min(512,8*(std::min(W_,H_)/8));
                // Reserve exactly two one-line slots above the inputs.
                // Applying a recommendation must not move the next targets.
                if(d.model.empty()&&badT&&maxT>=8){
                    if(ImGui::SmallButton(fmt(tr("Recommended Patch T: %d","推奨 Patch T: %d"),maxT).c_str())){d.patchT=maxT;settingsChanged=true;}
                }else if(d.model.empty()&&(!valValid||badSplit)&&T_>=32&&maxT<8){
                    if(ImGui::SmallButton(tr("Use 50% split / fitting Patch T","50% 分割と適合 Patch T"))){d.valFraction=.5;d.patchT=std::max(8,std::min(128,8*(T_/32)));settingsChanged=true;}
                }else ImGui::TextDisabled("%s",!d.model.empty()?tr("Patch T: existing model","Patch T: 学習済みモデル"):
                    !badT&&valValid?fmt(tr("Patch T %d fits split","Patch T %d は分割に適合"),d.patchT).c_str():tr("Patch T: check split","Patch T: 分割を確認"));
                if(d.model.empty()&&badXY&&maxXY>=8){
                    if(ImGui::SmallButton(fmt(tr("Recommended Patch XY: %d","推奨 Patch XY: %d"),std::min(128,maxXY)).c_str())){d.patchXY=std::min(128,maxXY);settingsChanged=true;}
                }else ImGui::TextDisabled("%s",!d.model.empty()?tr("Patch XY: existing model","Patch XY: 学習済みモデル"):
                    !badXY?fmt(tr("Patch XY %d fits image","Patch XY %d は画像に適合"),d.patchXY).c_str():tr("Patch XY: check image size","Patch XY: 画像サイズを確認"));
                gui::ProblemField patchT(!publicDeepCad&&d.model.empty()&&badT?trainReason:"");
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x*.48f);settingsChanged|=ImGui::InputInt("Patch T",&d.patchT);patchT.finish();
                gui::ProblemField patchXY(!publicDeepCad&&d.model.empty()&&badXY?trainReason:"");
                settingsChanged|=ImGui::InputInt("Patch XY",&d.patchXY);patchXY.finish();
                settingsChanged|=ImGui::InputInt("Batch size",&d.batch);settingsChanged|=ImGui::InputInt("Epochs",&d.epochs);
                settingsChanged|=ImGui::InputInt("Steps / epoch",&d.steps);ImGui::TextUnformatted("Validation batches");ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x*.6f);settingsChanged|=ImGui::InputInt("##validation-batches",&d.valBatches);
                ImGui::TextUnformatted("Held-out fraction");gui::ProblemField fraction(!publicDeepCad&&d.model.empty()&&(!valValid||badSplit)?trainReason:"");
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x*.6f);settingsChanged|=ImGui::InputDouble("##held-out",&d.valFraction,0,0,"%.3f");fraction.finish();
                settingsChanged|=ImGui::InputDouble("Learning rate",&d.lr,0,0,"%.6g");settingsChanged|=ImGui::InputInt("Seed",&d.seed);
                ImGui::TextWrapped("%s",tr("Train/held-out: each >= 2 x Patch T","Train/held-out は各 2×Patch T 以上"));
                detailText("training",tr("Train and held-out intervals must each have at least 2 × Patch T frames. No crossing member boundaries. Unmeasured motion frames are excluded from network learning, but acquired frames are copied to the result and kept for detection and traces.",
                    "Train と held-out それぞれに Patch T の 2 倍以上のフレームが必要です。記録をまたいで学習しません。揺れ未測定フレームは学習から除外しますが、取得済みなら登録済み元値を結果に保持します。"));
                ImGui::TreePop();
            }
            ImGui::TextDisabled(tr("Training uses all %d member frames","学習は member 全 %d frames"),T_);
            tip("Begin / Frames changes display and scan estimation, not training length. Short recordings offer fewer training examples.",
                "Begin / Frames は表示と走査推定範囲で、学習枚数ではありません。短い記録の学習例は限られます。");
            ImGui::EndDisabled();
            ImGui::TextWrapped("%s",cacheText().c_str());
            tip("Candidate means training settings match; exact input fingerprint is confirmed after exporting the full member. Train & preview trains only when necessary.",
                "候補ありは学習条件一致。入力指紋の一致は全記録の書き出し後に確認。学習＆プレビューは必要な時だけ学習します。");
            changed|=pathField("External denoised TYX movie",q_.external,L"Movie\0*.npy;*.tif;*.tiff\0");
            if(ImGui::SmallButton("Clear external")){q_.external.clear();changed=true;}
        }else{
            if(!q_.external.empty()){q_.external.clear();changed=true;}
            auto& f=q_.filters;
            if(f.time!=prep::FilterKind::None){changed|=ImGui::InputDouble(f.time==prep::FilterKind::Gaussian?"Sigma (frames)":"Odd window (frames)",&f.t,0,0,"%.2f");}
            if(f.xy!=prep::FilterKind::None){changed|=ImGui::InputDouble("X (px)",&f.x,0,0,"%.2f");changed|=ImGui::InputDouble("Y (px)",&f.y,0,0,"%.2f");}
            if(f.llr==neo2p::denoise::Method::MpHard||f.llr==neo2p::denoise::Method::Optimal){changed|=ImGui::InputInt("Patch side (px)",&f.llrPatch);f.llrPatch=std::clamp(f.llrPatch,2,128);}
            if(f.llr!=neo2p::denoise::Method::None)ImGui::TextDisabled("Local window fit (preview)");
        }
        bool detect=prep::usesDetection(q_.filters.scope),extract=prep::usesExtraction(q_.filters.scope);
        const bool detectChanged=ImGui::Checkbox(gui::pickText(gui::japaneseTooltips(),"Use for detection","検出に使う"),&detect);
        tip("Use the filtered movie for detection bins and ROI detection. Off: use the original registered movie.", "フィルタ後の動画を検出用ビンと ROI 検出に使用します。オフなら元の登録済み動画を使用します。");
        const bool extractChanged=ImGui::Checkbox(gui::pickText(gui::japaneseTooltips(),"Use for ROI extraction","ROI の抽出に使う"),&extract);
        tip("Use the filtered movie for F/Fneu/spks and saved data.bin. Off: extract from the original registered movie. With both off, Run skips denoising (preview/training still available).", "フィルタ後の動画を F/Fneu/spks と data.bin に使用します。オフなら元の登録済み動画から抽出します。両方オフなら Run はデノイズを行いません（プレビュー・学習は可能）。");
        if(detectChanged||extractChanged){q_.filters.scope=prep::filterScope(detect,extract);saved_.clear();}
        if(!publicDeepCad&&extract&&q_.filters.configured()){ImGui::TextColored(warn,"%s",tr("Filtered F/Fneu may be biased","フィルタ後の F/Fneu に偏りの可能性"));tip("F/Fneu/spks use the filtered movie.","F/Fneu/spks にフィルタ後の動画を使用。");}
        ImGui::EndDisabled();
        if(publicDeepCad){ImGui::PopStyleVar();ImGui::PopStyleColor(2);}
        if(changed){launchError_.clear();clearNative();reset();}
        else if(rangeChanged){if(q_.deepcadOutput.empty())verifiedFingerprint_.clear();reset();}
        if(settingsChanged){cancelRequested_=false;launchError_.clear();err_.clear();saved_.clear();cacheAt_=-10;
            if(q_.deepcadOutput.empty()&&!ready_)reset();}
        ImGui::SeparatorText("Handoff options");
        if(!joinedMembers_.empty()){
            if(ImGui::Checkbox(tr("Measure session motion on Run","Run で連結全体の揺れを計測"),&sessionMotionMeasure_))saved_.clear();
            tip("Existing motion table is preview-only for this member. Joined Run uses shared motion measurement (or None).","既存揺れ表は選択 member のプレビュー用。連結 Run は全体計測または None。");
            detailText("session",tr("Each member/lane trains or reuses DeepCAD independently unless an explicit model is selected. Save settings, then load in Signal Extraction.",
                "各 member/lane は明示モデルがなければ個別に学習・再利用。設定を保存して Signal Extraction で読み込んでください。"));
        }
        ImGui::TextDisabled("Preview xbin = 1");
        tip("Extraction can use a different x bin; pixel-sized filter settings then operate on that grid.","抽出時の xbin が異なる場合、画素単位の設定はビン後の格子に適用。");
        ImGui::EndDisabled();
    }
    fs::path cacheLocation()const{
        const auto* r=q_.recording.get();
        if(!r&&q_.reference.empty())return {};
        auto dir=r?cacheDir(*r)/"deepcad-rt"/("plane"+std::to_string(q_.path*std::min(r->adCh,kMaxChannels)+q_.lane)):
            q_.reference.parent_path()/"_cached"/"deepcad-rt"/"reference";
        if(q_.z!=0)dir/="z"+std::to_string(q_.z);
        return dir;
    }
    prep::DeepCadCacheState cacheState(){
        const auto key=prep::deepCadSettings(q_.filters.deepcad).dump()+cacheLocation().u8string()+verifiedFingerprint_;
        if(key!=cacheKey_||ImGui::GetTime()-cacheAt_>5.){
            cacheKey_=key;cacheAt_=ImGui::GetTime();
            cacheState_=prep::deepCadCacheState(q_.filters.deepcad,cacheLocation(),verifiedFingerprint_);
        }
        return cacheState_;
    }
    std::string cacheText(){
        if(!q_.filters.deepcad.model.empty())return tr("Model: explicit directory","モデル: 明示ディレクトリ");
        switch(cacheState()){
        case prep::DeepCadCacheState::Match:return tr("Cache: exact input/settings match","キャッシュ: 入力・設定一致");
        case prep::DeepCadCacheState::Candidate:return tr("Cache: matching-settings candidate","キャッシュ: 設定一致の候補あり");
        case prep::DeepCadCacheState::Missing:return tr("Cache: no matching model","キャッシュ: 一致モデルなし");
        default:return tr("Cache: not yet verified","キャッシュ: 未確認");
        }
    }
    struct Reasons{std::string train,infer,combine,save,rebuild;};
    Reasons actionReasons(){
        Reasons a;
        auto add=[](std::string& s,const std::string& v){if(!v.empty()){if(!s.empty())s+="\n";s+=v;}};
        std::string common;
        if(T_<=0)add(common,tr("Open a recording or reference first.","先に記録または参照を開いてください。"));
        if(deepjob_)add(common,tr("DeepCAD is running; wait or cancel.","DeepCAD 実行中。待機または中止してください。"));
        if(job_||pending_)add(common,tr("Preparing preview; wait.","プレビュー準備中。お待ちください。"));
        else if(!ready_)add(common,tr("Rebuild a valid preview first.","先に有効なプレビューを再構築してください。"));
        if(!launchError_.empty())add(common,launchError_);
        if(q_.motion&&ready_&&!result_.motionApplied){add(common,motionStatusText(result_.motionStatus));add(common,motionRemedy());}
        a.rebuild=T_<=0?tr("Open a recording first.","先に記録を開いてください。"):deepjob_?tr("Cancel DeepCAD before rebuilding.","先に DeepCAD を中止してください。"):"";
        a.save=common;
        if(!q_.recording)add(a.save,tr("External reference cannot be saved as extraction settings.","外部参照は抽出設定として保存できません。"));
        else if(q_.recording->Z!=1)add(a.save,tr("Save is for time series only (Z = 1).","保存は時系列（Z=1）のみ。"));
        if(!q_.external.empty())add(a.save,tr("External results are comparison-only; clear the external movie.","外部結果は比較専用です。外部動画を解除してください。"));
        std::string valid;
        if(!q_.filters.valid(valid))add(a.save,valid);
        const auto& d=q_.filters.deepcad;
        if(method_==deep){
            std::string device;
            if(prep::deepCadExe().empty())device=tr("DeepCAD executable was not found. Install the companion package.","DeepCAD の実行ファイルがありません。コンパニオンを配置してください。");
            else if(!prep::validateDeepCadDevice(d,device)){}
            const auto model=explicitModelReason(d);
            if(q_.filters.active()){add(a.save,device);add(a.save,model);}
            add(common,device);add(common,model);
            a.train=a.infer=a.combine=common;
            const auto trainFit=deepFitReason(d,true),inferFit=deepFitReason(d,false);
            if(!d.model.empty()){
                add(a.train,tr("Explicit model: use Start inference, or Use recording cache to train.","明示モデル: 推論を開始、または記録キャッシュを選んで学習。"));
                add(a.combine,a.train);
            }else{
                add(a.train,trainFit);add(a.combine,trainFit);
                if(cacheState()==prep::DeepCadCacheState::Missing)add(a.infer,tr("No matching cached model. Train first or choose an explicit model.","一致する学習済みモデルがありません。先に学習するか明示モデルを選択してください。"));
            }
            add(a.infer,inferFit);add(a.combine,inferFit);
        }else a.train=a.infer=a.combine=tr("Select DeepCAD-RT to use this action.","DeepCAD-RT を選択してください。");
        if(!prep::deepCadAvailableInBuild)a.train=a.infer=a.combine=tr(prep::deepCadBuildReason,"研究室内の版でのみ使える");
        return a;
    }
    void footer(){
        auto reasons=actionReasons();
        auto button=[&](const char* label,const std::string& why,float width){
            const bool disabled=!why.empty();
            if(disabled)ImGui::PushStyleColor(ImGuiCol_Text,ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::BeginDisabled(disabled);const bool hit=ImGui::Button(label,ImVec2(width,0));ImGui::EndDisabled();
            if(disabled)ImGui::PopStyleColor();
            disabledReasonTip(why);return hit;
        };
        const float half=(ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ItemSpacing.x)/2;
        if(button(tr("Rebuild preview","プレビュー再構築"),reasons.rebuild,half)){if(q_.deepcadOutput.empty())verifiedFingerprint_.clear();reset();reasons=actionReasons();}
        ImGui::SameLine();
        if(button(tr("Save run settings","Run 設定を保存"),reasons.save,half)){fs::path f;if(saveCurrentSettings(f,err_))saved_=f.u8string();}
        useForExtraction(reasons.save);
        if(button(tr("Train & preview","学習＆プレビュー"),reasons.combine,-1)){startDeep(false,true);reasons=actionReasons();}
        if(button(tr("Start training","学習開始"),reasons.train,half)){startDeep(true);reasons=actionReasons();}
        ImGui::SameLine();if(button(tr("Start inference","推論開始"),reasons.infer,half))startDeep(false);
        const bool anyJob=deepjob_||job_||pending_||viewJob_||traceJob_;
        const bool longView=viewJob_&&(viewJob_->projection!=Projection::Frame||ImGui::GetTime()-viewJobStart_>=.25);
        const bool busy=deepjob_||job_||pending_||longView||traceJob_;
        const bool cancelable=busy||playing_;
        if(button(tr("Cancel current work","処理を中止"),cancelable?"":tr("No job is running.","実行中の処理はありません。"),-1)){
            cancelRequested_=true;
            if(deepjob_)deepjob_->cancel=true;
            if(job_){job_->cancel=true;pending_=false;ready_=false;}
            if(pending_){pending_=false;ready_=false;}
            if(viewJob_)viewJob_->cancel=true;
            if(traceJob_)traceJob_->cancel=true;
            if(viewJob_||dirty_){viewCanceled_=true;dirty_=false;}
            if(traceJob_||roiDirty_){traceCanceled_=true;roiDirty_=false;}
            playing_=false;
        }
        ImGui::Separator();
        std::string status,summary,details=deepDetails_;
        auto append=[&](const std::string& x){if(!x.empty()){if(!details.empty())details+="\n";details+=x;}};
        float progress=0;bool problem=false;
        if(cancelRequested_&&anyJob)status=tr("Canceling…","中止処理中…");
        else if(deepjob_){
            prep::DeepCadProgressState p;std::string warning;
            {std::lock_guard<std::mutex> l(deepjob_->mutex);p=deepjob_->status;warning=deepjob_->warning;}
            using Stage=prep::DeepCadProgressState::Stage;
            if((p.stage==Stage::Train||p.stage==Stage::Validate)&&p.epochs<=0)status=tr("Preparing training","学習を準備中");
            else if(p.stage==Stage::Train||p.stage==Stage::Validate){
                status=fmt("%s %d/%d · %d/%d",p.stage==Stage::Train?tr("Training","学習"):tr("Validation","検証"),p.epoch,p.epochs,p.stage==Stage::Train?p.step:p.batch,p.stage==Stage::Train?p.steps:p.batches);
                progress=p.trainFraction();summary=fmt("Elapsed %.1fs · ETA %s",p.elapsed,p.eta<0?"—":fmt("%.1fs",p.eta).c_str());
                if(p.haveLoss)summary+=fmt(" · loss %.5g",p.loss);
                for(const auto& h:p.history)append(fmt("Epoch %d train %.6g val %.6g",h.number,h.train,h.val));
            }else if(p.stage==Stage::Infer){status=fmt("%s %lld/%lld",tr("Inference tiles","推論タイル"),p.tile,p.tiles);progress=p.inferFraction();summary=p.eta>=0?fmt("ETA %.1fs",p.eta):"";}
            else if(p.stage==Stage::Cache)status=tr("Using cached model","キャッシュ使用");
            else if(p.stage==Stage::Noise)status=tr("Checking temporal noise","時間ノイズを検査");
            else if(p.stage==Stage::Write)status=tr("Writing output","出力を書込中");
            else if(p.stage==Stage::Done)status=tr("Finishing","完了処理中");
            else status=tr("Preparing DeepCAD input","DeepCAD 入力準備中");
            append(warning);append("Running in neo2p_deepcad.exe");
        }else if(job_||pending_)status=tr("Preparing preview","プレビュー準備中");
        else if(!launchError_.empty()||!err_.empty()){status=tr("Action needs attention","処理を確認してください");summary=firstLine(!launchError_.empty()?launchError_:err_,90);append(launchError_);append(err_);problem=true;}
        else if(cancelRequested_){status=tr("Canceled","中止しました");summary=tr("Canceled by user","利用者が中止しました");}
        else if(viewJob_&&viewJob_->projection!=Projection::Frame){status=tr("Computing projection","投影を計算中");progress=float(viewJob_->progress)/std::max(1,result_.count());summary=fmt("%d/%d frames",int(viewJob_->progress),result_.count());}
        else if(method_==deep&&!deepStatus_.empty()){status=deepStatus_;summary=deepSummary_;progress=1;}
        else if(ready_){status=tr("Preview ready","プレビュー準備完了");progress=1;}
        else status=tr("No preview","プレビューなし");
        const bool previous=displayDeepValid_&&!q_.deepcadOutput.empty()&&prep::deepCadSettings(displayDeep_)!=prep::deepCadSettings(q_.filters.deepcad);
        if(previous&&!deepjob_&&!cancelRequested_){summary=tr("Showing previous inference settings","以前の設定の推論結果を表示中");append(tr("The current training/inference settings changed, but the existing comparison was preserved. Run inference again to preview the new settings.","学習・推論設定を変更しました。既存結果は保持しています。新設定を比較するには再度推論してください。"));}
        if(method_==deep&&!deepjob_&&!reasons.train.empty()&&!previous&&ready_&&q_.deepcadOutput.empty()&&!problem&&!cancelRequested_){
            problem=true;summary=firstLine(reasons.train,90);append(reasons.train);
        }
        append(deepWarning_);append(deepNoise_);append(reasons.save);
        ImGui::TextColored(problem?warn:ImGui::GetStyleColorVec4(ImGuiCol_Text),"%s",firstLine(status,75).c_str());gui::problemFieldTip(details);
        ImGui::ProgressBar(std::clamp(progress,0.f,1.f),ImVec2(-1,0),(busy||cancelRequested_)?"":(ready_?"Ready":""));
        ImGui::TextUnformatted(summary.empty()?" ":firstLine(summary,75).c_str());gui::problemFieldTip(summary);
        ImGui::TextDisabled("%s",saved_.empty()?tr("Settings not saved","設定未保存"):tr("Run settings saved","Run 設定保存済み"));
        if(!saved_.empty()){ImGui::SameLine();if(ImGui::SmallButton(tr("Copy path","パスをコピー")))ImGui::SetClipboardText(saved_.c_str());gui::problemFieldTip(saved_);}
        ImGui::SameLine();detailText("actions",details.empty()?tr("Actions and progress","操作と進捗"):details);
    }
    // "Use this setting for Signal extraction": the run settings saved as soon as they can be, and
    // handed to Signal extraction (preprocess_handoff.h), again each time they change and are saved.
    void useForExtraction(const std::string& whyNotSave){
        if(ImGui::Checkbox(tr("Use this setting for Signal extraction","この設定を Signal extraction で使う"),&useForExtraction_)&&!useForExtraction_){
            // off: Signal extraction stops using what it uses now (this window's, or the earlier one until this window's is out)
            prep::removeHandoff(sessionPaths_,handedOff_.empty()?earlierHandoff_:handedOff_);
            handedOff_.clear();earlierHandoff_.clear();
        }
        tip("On: the run settings are saved when the preview allows it (again after each change), and the Signal extraction window "
            "of these recordings loads them by itself (Advanced preprocess settings there). Off: it stops using them.",
            "オン: プレビューが保存できる状態になったら Run 設定を保存し (変えるたびに保存し直す)、同じ記録の Signal extraction のウィンドウが"
            "自動で読み込む (そこの Advanced preprocess settings)。オフ: Signal extraction はこの設定を使うのをやめる");
        if(!useForExtraction_){
            if(!earlierHandoff_.empty()){
                ImGui::TextDisabled("%s",tr("Signal extraction uses settings handed over before","Signal extraction は前に渡した設定を使っています"));
                gui::problemFieldTip(earlierHandoff_);ImGui::SameLine();
                if(ImGui::SmallButton(tr("Stop##handoff","やめる##handoff")))prep::removeHandoff(sessionPaths_,earlierHandoff_),earlierHandoff_.clear();
            }
            return;
        }
        if(saved_.empty()&&whyNotSave.empty()&&err_.empty()){fs::path f;if(saveCurrentSettings(f,err_))saved_=f.u8string();}
        if(!saved_.empty()&&saved_!=handedOff_){
            std::string e;
            if(prep::writeHandoff(sessionPaths_,fs::u8path(saved_),e))handedOff_=saved_,earlierHandoff_.clear();else err_=e;
        }
        if(!saved_.empty()&&saved_==handedOff_)ImGui::TextDisabled("%s",tr("Signal extraction uses these settings","Signal extraction はこの設定を使います"));
        else if(!handedOff_.empty())ImGui::TextDisabled("%s",tr("Signal extraction uses the settings saved before (these: not yet savable)",
                                                                  "Signal extraction は前に保存した設定を使っています (いまの設定はまだ保存できません)"));
        else ImGui::TextDisabled("%s",tr("Not yet: the settings cannot be saved yet","まだです: 設定をまだ保存できません"));
        if(!whyNotSave.empty()&&saved_.empty())gui::problemFieldTip(whyNotSave);
    }
    void scanInfo(bool& changed){
        const auto& root=result_.scan->manifest();const auto& member=root.at("members").at(0);
        ImGui::TextDisabled("ID %s (%s kernel)",result_.scan->id().c_str(),result_.scan->kernel()==scan::PhaseKernel::Short?"short":"long");
        for(const auto& a:member.at("lanes"))if(a.at("plane")==q_.path&&a.at("lane")==q_.lane){
            const auto& e=a.at("estimate");bool applied=e.value("applied",false);ImGui::TextWrapped("%s",applied?e.value("method",std::string()).c_str():"No correction (fallback)");
            if(applied)ImGui::Text("Applied: %.3f, tau %.3f",e.at(e.value("phase_only",false)?"applied_effective_phase":"applied_delta").get<double>(),e.at("applied_tau").get<double>());
            const auto fallback=e.value("fallback",std::string());if(!fallback.empty()){ImGui::PushStyleColor(ImGuiCol_Text,warn);ImGui::TextWrapped("%s",fallback.c_str());ImGui::PopStyleColor();}
            for(const auto& key:{"effective_phase","noise_tau","joint_tau","joint_delta"}){
                if(!e.contains(key))continue;const auto& v=e.at(key);const auto& ci=v.at("interval95");
                if(v.value("valid",false))ImGui::Text("%s: %.3f [%.3f, %.3f]",key,v.at("value").get<double>(),ci[0].get<double>(),ci[1].get<double>());
                else ImGui::TextDisabled("%s: unresolved",key);
            }
            tip("Approximate 95% block intervals in central pixel dwell units; not hardware confidence intervals.","中央画素滞在時間単位の近似95%ブロック区間。ハードウェアの信頼区間ではない。");
            auto d=a.value("diagnostic",json::object());if(!d.is_object()||!d.contains("geometry_proposal"))continue;
            auto p=d.at("geometry_proposal");ImGui::TextWrapped("Proposal: %s",p.value("reason",std::string()).c_str());
            const auto fit=p.value("fill",json::object());const bool valid=fit.value("valid",false);const auto fill=p.value("fill_best_candidate",json());
            if(fill.is_number())ImGui::Text("Fill %s %.3f",valid?"suggestion":"candidate (unresolved)",fill.get<double>());
            if(q_.scan==prep::ScanMode::Auto&&!ViewScan::hasMetadata(*q_.recording)&&p.value("bidirectional_evidence",false)&&valid&&ImGui::SmallButton("Use suggested geometry")){
                q_.geometry={true,0,fit.at("value").get<double>()};changed=true;
            }
        }
    }
    using Range=std::pair<float,float>;
    Range range(const std::vector<float>& a)const{
        std::vector<float> b;const size_t step=std::max(size_t(1),a.size()/65536);
        for(size_t i=0;i<a.size();i+=step)if(neo2p::core::finiteBits(a[i]))b.push_back(a[i]);
        if(b.empty())return {0,1};
        std::sort(b.begin(),b.end());float lo=b[b.size()/100],hi=b[size_t((b.size()-1)*.995)];
        if(!(hi>lo)){const float eps=std::max(1e-5f,std::abs(lo)*1e-6f);lo-=eps;hi+=eps;}
        return {lo,hi};
    }
    void recolor(){
        if(displayBefore_.empty()||displayBefore_.size()!=displayAfter_.size())return;
        const auto ra=range(displayBefore_),rb=range(displayAfter_);
        displayedRange_[0]=ra;displayedRange_[1]=rb;
        if(rangeMode_==RangeMode::After)displayedRange_[0]=displayedRange_[1]=rb;
        else if(rangeMode_==RangeMode::Union)displayedRange_[0]=displayedRange_[1]={std::min(ra.first,rb.first),std::max(ra.second,rb.second)};
        else if(rangeMode_==RangeMode::Manual&&neo2p::core::finiteBits(manualMin_)&&neo2p::core::finiteBits(manualMax_)&&manualMax_>manualMin_)
            displayedRange_[0]=displayedRange_[1]={manualMin_,manualMax_};
        std::vector<uint32_t> rgb(displayBefore_.size());unobserved_=false;
        beforeFinite_=beforeLow_=beforeHigh_=0;
        auto gray=[&](const auto& v,Range r,gui::Texture& tex,bool before){
            for(size_t i=0;i<v.size();++i){
                if(!neo2p::core::finiteBits(v[i])){rgb[i]=0xffb030b0u;unobserved_=true;continue;}
                if(before){++beforeFinite_;beforeLow_+=v[i]<r.first;beforeHigh_+=v[i]>r.second;}
                const uint32_t g=uint32_t(std::clamp((double(v[i])-r.first)/(double(r.second)-r.first),0.,1.)*255);
                rgb[i]=0xff000000u|g*0x10101u;
            }
            tex.upload(rgb,W_,H_);
        };
        gray(displayBefore_,displayedRange_[0],tex_[0],true);gray(displayAfter_,displayedRange_[1],tex_[1],false);
        std::vector<float> diff(displayBefore_.size(),std::numeric_limits<float>::quiet_NaN());
        for(size_t i=0;i<diff.size();++i)if(neo2p::core::finiteBits(displayBefore_[i])&&neo2p::core::finiteBits(displayAfter_[i]))diff[i]=displayAfter_[i]-displayBefore_[i];
        const auto d=range(diff);residualScale_=std::max({std::abs(d.first),std::abs(d.second),1e-5f});
        for(size_t i=0;i<diff.size();++i){
            if(!neo2p::core::finiteBits(diff[i])){rgb[i]=0xffb030b0u;continue;}
            const float v=std::clamp(diff[i]/residualScale_,-1.f,1.f),m=std::abs(v);
            const uint32_t r=uint32_t((v>=0?255.f:0.f)*m),g=uint32_t((v>=0?150.f:210.f)*m),b=uint32_t((v>=0?25.f:235.f)*m);
            rgb[i]=0xff000000u|r|(g<<8)|(b<<16);
        }
        tex_[2].upload(rgb,W_,H_);haveTexture_=true;
    }
    void upload(prep::PreviewSeries&& v){displayBefore_=std::move(v.before);displayAfter_=std::move(v.after);recolor();}
    void pollSeries(){
        if(viewJob_&&viewJob_->done){viewJob_->thread.join();
            if(!viewJob_->cancel&&viewJob_->ok&&!dirty_){shownFrame_=viewJob_->frame;shownMean_=viewJob_->mean;shownProjection_=viewJob_->projection;upload(std::move(viewJob_->result));}
            else if(!viewJob_->cancel&&!viewJob_->ok)err_=viewJob_->err;
            viewJob_.reset();viewJobStart_=0;
        }
        if(traceJob_&&traceJob_->done){traceJob_->thread.join();
            if(!traceJob_->cancel&&traceJob_->ok&&!roiDirty_){
                auto& v=traceJob_->result;traceBefore_=std::move(v.before);traceAfter_=std::move(v.after);
                traceBeforeCount_=std::move(v.beforeCount);traceAfterCount_=std::move(v.afterCount);
                xs_.resize(traceBefore_.size());traceDifference_.resize(xs_.size());traceEqual_=true;
                for(size_t k=0;k<xs_.size();++k){
                    xs_[k]=float(result_.begin+k);
                    const bool a=neo2p::core::finiteBits(traceBefore_[k]),b=neo2p::core::finiteBits(traceAfter_[k]);
                    traceDifference_[k]=a&&b?traceAfter_[k]-traceBefore_[k]:std::numeric_limits<float>::quiet_NaN();
                    if(a!=b||(a&&traceBefore_[k]!=traceAfter_[k]))traceEqual_=false;
                }
            }else if(!traceJob_->cancel&&!traceJob_->ok)err_=traceJob_->err;
            traceJob_.reset();
        }
    }
    void render(){
        if(!dirty_)return;
        if(viewJob_){viewJob_->cancel=true;return;}
        dirty_=false;viewCanceled_=false;cancelRequested_=false;viewJob_=std::make_unique<SeriesJob>();viewJobStart_=ImGui::GetTime();auto* j=viewJob_.get();
        const int first=frame_,count=average_;const auto proj=projection_;j->frame=first;j->mean=count;j->projection=proj;
        j->thread=std::thread([this,j,first,count,proj]{try{
            if(proj==Projection::Frame)j->ok=prep::previewMeans(result_,first,count,j->result,j->cancel,j->err,&j->progress);
            else j->ok=prep::previewProjection(result_,prep::PreviewProjection(int(proj)-1),j->result,j->cancel,j->err,&j->progress);
        }catch(const std::exception& e){j->err=e.what();}j->done=true;});
    }
    void resetZoom(){zoom_=1;cx_=cy_=.5f;}
    double pixelYRatio()const{
        const auto* r=q_.recording.get();
        return (r&&r->cfg.step[1]>0&&r->cfg.step[2]>0)?(r->cfg.step[2]/r->cfg.step[1]):1.;
    }
    double displayAspect()const{
        if(W_<=0||H_<=0)return 1.;
        const double yRatio=lineSkipInterp_?pixelYRatio():1.;
        return (double(H_)*yRatio)/double(W_);
    }
    void setZoom(float z,float u=.5f,float v=.5f){
        const float old=1.f/zoom_,nw=1.f/z;
        const float x0=std::clamp(cx_-old*.5f,0.f,1.f-old),y0=std::clamp(cy_-old*.5f,0.f,1.f-old);
        cx_=std::clamp(x0+u*old-u*nw,0.f,1.f-nw)+nw*.5f;
        cy_=std::clamp(y0+v*old-v*nw,0.f,1.f-nw)+nw*.5f;zoom_=z;
    }
    void setFrame(int relative){
        if(!ready_||!result_.count())return;
        relative=std::clamp(relative,0,result_.count()-1);
        if(frame_!=relative||projection_!=Projection::Frame){projection_=Projection::Frame;frame_=relative;frameAbsolute_=result_.begin+relative;dirty_=true;viewCanceled_=false;}
    }
    void image(int i,float w,float h,bool split=false,bool waitingDeep=false){
        const float span=1.f/zoom_,x0=std::clamp(cx_-span*.5f,0.f,1.f-span),y0=std::clamp(cy_-span*.5f,0.f,1.f-span);
        ImGui::PushID(i+(split?10:0));
        ImGui::InvisibleButton("##image",ImVec2(w,h),ImGuiButtonFlags_MouseButtonLeft|ImGuiButtonFlags_MouseButtonRight);
        const auto p=ImGui::GetItemRectMin(),q=ImGui::GetItemRectMax(),mouse=ImGui::GetIO().MousePos;
        auto* dl=ImGui::GetWindowDrawList();const ImVec2 uv0(x0,y0),uv1(x0+span,y0+span);
        const float divider=p.x+split_*w;
        dl->PushClipRect(p,q,true);
        auto draw=[&](int k){dl->AddImage(ImTextureID(tex_[k].srv),p,q,uv0,uv1);};
        if(split){
            dl->PushClipRect(p,ImVec2(divider,q.y),true);draw(0);dl->PopClipRect();
            dl->PushClipRect(ImVec2(divider,p.y),q,true);draw(1);dl->PopClipRect();
            dl->AddLine(ImVec2(divider,p.y),ImVec2(divider,q.y),IM_COL32(255,220,100,255),2);
            dl->AddRectFilled(ImVec2(divider-4,p.y+h*.45f),ImVec2(divider+4,p.y+h*.55f),IM_COL32(255,220,100,255),2);
        }else draw(i);
        if(waitingDeep&&(i==1||split)){
            const auto text=tr("Run inference to see DeepCAD output","推論すると DeepCAD 出力を表示");
            const auto size=ImGui::CalcTextSize(text);const float x=p.x+std::max(6.f,(w-size.x)*.5f),y=q.y-size.y-10;
            dl->AddRectFilled(ImVec2(p.x,y-4),q,IM_COL32(0,0,0,155));dl->AddText(ImVec2(x,y),IM_COL32(220,220,220,255),text);
        }
        if(rx_>=0&&ry_>=0){
            const float x=p.x+((rx_+.5f)/W_-x0)/span*w,y=p.y+((ry_+.5f)/H_-y0)/span*h;
            const float dx=w/(span*W_),dy=h/(span*H_);const auto color=IM_COL32(255,210,60,255);
            if(roiRadius_==0)dl->AddRect(ImVec2(x-dx*.5f,y-dy*.5f),ImVec2(x+dx*.5f,y+dy*.5f),color,0,0,1.5f);
            else dl->AddEllipse(ImVec2(x,y),ImVec2(roiRadius_*dx,roiRadius_*dy),color,0,48,1.5f);
        }
        dl->PopClipRect();
        if(ImGui::IsItemHovered()){
            const float u=std::clamp((mouse.x-p.x)/w,0.f,1.f),v=std::clamp((mouse.y-p.y)/h,0.f,1.f);
            hoverX_=std::clamp(int((x0+u*span)*W_),0,W_-1);hoverY_=std::clamp(int((y0+v*span)*H_),0,H_-1);
            if(ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)){resetZoom();splitDragging_=false;}
            else if(ImGui::IsMouseClicked(ImGuiMouseButton_Left)){
                splitDragging_=split&&std::abs(mouse.x-divider)<12.f;
                if(!splitDragging_){rx_=hoverX_;ry_=hoverY_;roiDirty_=true;}
            }
            if(ImGui::GetIO().MouseWheel!=0){ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);setZoom(std::clamp(zoom_*std::pow(1.22f,ImGui::GetIO().MouseWheel),1.f,16.f),u,v);}
        }
        if(split&&splitDragging_){
            if(ImGui::IsMouseDown(ImGuiMouseButton_Left))split_=std::clamp((mouse.x-p.x)/w,.02f,.98f);
            else splitDragging_=false;
        }
        if(ImGui::IsItemActive()&&ImGui::IsMouseDragging(ImGuiMouseButton_Right)){
            const auto d=ImGui::GetIO().MouseDelta;cx_=std::clamp(cx_-d.x/w*span,span*.5f,1-span*.5f);cy_=std::clamp(cy_-d.y/h*span,span*.5f,1-span*.5f);
        }
        ImGui::PopID();
    }
    bool scanApplied()const{
        if(!result_.scan)return false;
        try{for(const auto& a:result_.scan->manifest().at("members").at(0).at("lanes"))
            if(a.at("plane")==q_.path&&a.at("lane")==q_.lane)return a.at("estimate").value("applied",false);}
        catch(...){}return false;
    }
    std::string preparedStage()const{
        if(!q_.recording)return "reference";std::string s;if(scanApplied())s="scan";
        if(result_.motionApplied){if(!s.empty())s+=" + ";s+="motion";}
        return s.empty()?"raw":s;
    }
    std::string beforeLabel()const{return "Before: "+(!q_.deepcadOutput.empty()?preparedStage():(q_.recording?"raw":"reference"));}
    std::string afterLabel()const{
        if(!q_.external.empty())return "After: external";std::string s=preparedStage();
        if(method_==deep){if(!q_.deepcadOutput.empty())s+=" + DeepCAD-RT";else s+=tr(" (DeepCAD pending)"," (DeepCAD 未推論)");}
        else if(method_!=0){s+=" + ";if(q_.filters.gat)s+="GAT ";s+=methodLabel();}
        return "After: "+s;
    }
    void colorbar(){
        const float w=std::min(160.f,ImGui::GetContentRegionAvail().x*.36f),h=ImGui::GetFontSize()*.55f;
        ImGui::Text("-%g",residualScale_);ImGui::SameLine();
        const auto p=ImGui::GetCursorScreenPos();auto* dl=ImGui::GetWindowDrawList();const float y=p.y+(ImGui::GetTextLineHeight()-h)*.5f;
        dl->AddRectFilledMultiColor(ImVec2(p.x,y),ImVec2(p.x+w*.5f,y+h),IM_COL32(0,210,235,255),IM_COL32(0,0,0,255),IM_COL32(0,0,0,255),IM_COL32(0,210,235,255));
        dl->AddRectFilledMultiColor(ImVec2(p.x+w*.5f,y),ImVec2(p.x+w,y+h),IM_COL32(0,0,0,255),IM_COL32(255,150,25,255),IM_COL32(255,150,25,255),IM_COL32(0,0,0,255));
        ImGui::Dummy(ImVec2(w,ImGui::GetTextLineHeight()));ImGui::SameLine();ImGui::Text("+%g",residualScale_);
        ImGui::SameLine();ImGui::TextDisabled("After - Before");tip("Cyan: negative, black: zero, orange: positive. Symmetric percentile-based scale.","シアン: 負、黒: 0、橙: 正。パーセンタイルに基づく対称レンジ。");
    }
    int expectedROI()const{
        int n=0;for(int y=std::max(0,ry_-roiRadius_);y<=std::min(H_-1,ry_+roiRadius_);++y)
            for(int x=std::max(0,rx_-roiRadius_);x<=std::min(W_-1,rx_+roiRadius_);++x)
                if((x-rx_)*(x-rx_)+(y-ry_)*(y-ry_)<=roiRadius_*roiRadius_)++n;
        return n;
    }
    void trace(){
        if(rx_<0||ry_<0){rx_=W_/2;ry_=H_/2;roiDirty_=true;}
        if(roiDirty_){
            traceCanceled_=false;
            if(traceJob_)traceJob_->cancel=true;
            else{
                roiDirty_=false;cancelRequested_=false;traceBefore_.clear();traceAfter_.clear();traceBeforeCount_.clear();traceAfterCount_.clear();xs_.clear();traceDifference_.clear();
                traceJob_=std::make_unique<SeriesJob>();auto* j=traceJob_.get();
                const int x=rx_,y=ry_,r=roiRadius_;
                j->thread=std::thread([this,j,x,y,r]{try{j->ok=prep::previewTraces(result_,x,y,r,j->result,j->cancel,j->err,&j->progress,true);}catch(const std::exception& e){j->err=e.what();}j->done=true;});
            }
        }
        if(traceJob_){
            ImGui::ProgressBar(float(traceJob_->progress)/std::max(1,result_.count()),ImVec2(-1,0));
            ImGui::Text(tr("Computing ROI trace %d / %d","ROI 時系列を計算中 %d / %d"),int(traceJob_->progress),result_.count());
            // This button cancels only the trace; a simultaneous DeepCAD
            // job must continue to show its progress in the main footer.
            ImGui::SameLine();if(ImGui::SmallButton(tr("Cancel trace","時系列を中止"))){traceJob_->cancel=true;roiDirty_=false;traceCanceled_=true;}
        }else if(traceCanceled_){if(ImGui::SmallButton(tr("Recompute trace","時系列を再計算")))roiDirty_=true;}
        ImGui::Checkbox(tr("Fit After","After に Y 軸合わせ"),&fitAfter_);ImGui::SameLine();
        ImGui::Checkbox(tr("Residual trace","差分時系列"),&residualTrace_);
        tip("After minus Before at the circular ROI in original intensity units.","円形 ROI の補正後−補正前を元の強度単位で表示。");
        if(!xs_.empty()&&traceEqual_&&!residualTrace_){ImGui::SameLine();ImGui::TextDisabled("%s",tr("Before = After (same values)","Before = After（同じ値）"));}
        if(frame_>=0&&size_t(frame_)<traceBeforeCount_.size()&&size_t(frame_)<traceAfterCount_.size()){
            const int a=traceBeforeCount_[size_t(frame_)],b=traceAfterCount_[size_t(frame_)],expected=expectedROI();
            if(a<expected||b<expected){ImGui::SameLine();ImGui::Text(tr("Observed pixels: Before %d/%d · After %d/%d","観測画素: 前 %d/%d・後 %d/%d"),a,expected,b,expected);}
        }
        auto& input=ImPlot::GetInputMap();const auto oldPan=input.Pan;input.Pan=ImGuiMouseButton_Right;
        if(ImPlot::BeginPlot("##trace",ImVec2(-1,-1))){
            // ImPlot's major X grid (e.g. at 100) looks like a second
            // frame cursor. Keep the axis ticks and horizontal Y grid only.
            ImPlot::SetupAxes("Frame (0-based)",residualTrace_?"After - Before":"Intensity",ImPlotAxisFlags_AutoFit|ImPlotAxisFlags_NoGridLines,ImPlotAxisFlags_AutoFit);
            if(!xs_.empty()){
                ImPlotSpec before;before.LineColor=ImVec4(.66f,.69f,.72f,.95f);before.LineWeight=1.f;if(fitAfter_)before.Flags=ImPlotItemFlags_NoFit;
                ImPlotSpec after;after.LineColor=ImVec4(1.f,.58f,.20f,1.f);after.LineWeight=2.f;
                if(residualTrace_)ImPlot::PlotLine("After - Before",xs_.data(),traceDifference_.data(),int(xs_.size()),after);
                else{ImPlot::PlotLine("Before",xs_.data(),traceBefore_.data(),int(xs_.size()),before);ImPlot::PlotLine("After",xs_.data(),traceAfter_.data(),int(xs_.size()),after);}
            }
            if(ImPlot::IsPlotHovered()&&ImGui::IsMouseDown(ImGuiMouseButton_Left)){setFrame(int(std::llround(ImPlot::GetPlotMousePos().x))-result_.begin);playing_=false;}
            const int t=result_.begin+(haveTexture_&&shownProjection_==Projection::Frame?shownFrame_:frame_);const auto lim=ImPlot::GetPlotLimits();
            const ImVec2 a=ImPlot::PlotToPixels(t,lim.Y.Min),b=ImPlot::PlotToPixels(t,lim.Y.Max);
            ImPlot::PushPlotClipRect();auto* dl=ImPlot::GetPlotDrawList();
            if(haveTexture_&&shownProjection_==Projection::Frame&&shownMean_>1){
                const auto right=ImPlot::PlotToPixels(std::min(result_.begin+result_.count()-1,t+shownMean_-1)+.5,lim.Y.Max);
                const auto left=ImPlot::PlotToPixels(t-.5,lim.Y.Min);
                dl->AddRectFilled(ImVec2(left.x,b.y),ImVec2(right.x,a.y),IM_COL32(100,180,230,35));
            }
            dl->AddLine(a,b,IM_COL32(110,240,230,230),1.5f);ImPlot::PopPlotClipRect();ImPlot::EndPlot();
        }
        input.Pan=oldPan;
    }
    void view(){
        ImGui::SeparatorText("Before / after preview");
        if(!ready_){ImGui::TextDisabled("%s",job_?tr("Preparing selected frames...","選択範囲を準備中..."):tr("No preview","プレビューなし"));return;}
        const bool waitingDeep=method_==deep&&q_.deepcadOutput.empty()&&q_.external.empty();
        const auto desc=beforeLabel()+"  |  "+afterLabel();ImGui::TextWrapped("%s",desc.c_str());
        if(!result_.notice.empty())detailText("preview",result_.notice);
        const int n=result_.count();
        const bool keys=ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)&&!ImGui::GetIO().WantTextInput&&!ImGui::IsAnyItemActive();
        if(keys){
            if(ImGui::IsKeyPressed(ImGuiKey_Space,false)){if(projection_!=Projection::Frame)setFrame(frame_);playing_=!playing_;}
            if(ImGui::IsKeyPressed(ImGuiKey_LeftArrow)){setFrame(frame_-1);playing_=false;}
            if(ImGui::IsKeyPressed(ImGuiKey_RightArrow)){setFrame(frame_+1);playing_=false;}
            if(ImGui::IsKeyPressed(ImGuiKey_Tab,false))comparison_=Comparison::Blink;
        }
        if(ImGui::Button(playing_?"Pause":"Play")){if(projection_!=Projection::Frame)setFrame(frame_);playing_=!playing_;}ImGui::SameLine();
        if(ImGui::SmallButton("<"))setFrame(frame_-1);ImGui::SameLine();if(ImGui::SmallButton(">"))setFrame(frame_+1);
        int absolute=result_.begin+frame_;ImGui::SameLine();ImGui::SetNextItemWidth(135);
        if(ImGui::SliderInt("Frame (0-based)",&absolute,result_.begin,result_.begin+n-1))setFrame(absolute-result_.begin);
        ImGui::SameLine();ImGui::TextDisabled("/ %d",T_-1);
        if(playing_&&!viewJob_&&!dirty_&&ImGui::GetTime()-lastPlay_>.12){setFrame((frame_+1)%n);lastPlay_=ImGui::GetTime();}
        const char* projections[]={"Frame","Mean","Std","Max"};
        int proj=int(projection_);ImGui::SetNextItemWidth(100);
        if(ImGui::Combo("Display",&proj,projections,4)){projection_=Projection(proj);playing_=false;dirty_=true;}
        if(projection_==Projection::Frame){ImGui::SameLine();ImGui::SetNextItemWidth(100);dirty_|=ImGui::SliderInt("Mean N",&average_,1,n);}
        tip("Frame averages the following N frames; projections use all selected frames, only observed samples.","Frame は続く N 枚の平均。投影は選択範囲全体の観測値のみ。");
        const char* comparisons[]={"Side-by-side","Split","Blink / hold","3-up residual","Before | residual"};
        int compare=int(comparison_);ImGui::SameLine();ImGui::SetNextItemWidth(160);
        if(ImGui::Combo("Compare",&compare,comparisons,5))comparison_=Comparison(compare);
        const char* rangeNames[]={"Auto (independent)","Common (After)","Common (Union)","Manual min/max"};
        int mode=int(rangeMode_);ImGui::SetNextItemWidth(190);
        if(ImGui::Combo("Display range",&mode,rangeNames,4)){
            if(mode==int(RangeMode::Manual)){manualMin_=displayedRange_[1].first;manualMax_=displayedRange_[1].second;}
            rangeMode_=RangeMode(mode);rangeExplicit_=true;recolor();
        }
        tip("Auto maps each image's p1–99.5 independently (may hide amplitude/offset changes); Common (After) uses After for both, so Before can clip to black or white. This affects display only, not pixel values or traces. Union spans both; Manual uses a shared numeric range.",
            "Auto は各画像の p1–99.5（振幅・オフセット変化を隠す場合あり）。Common (After) は後画像基準のため Before が黒・白に飽和することがあります。表示のみで、画素値や時系列は不変。Union は両方、Manual は共通数値レンジ。");
        if(rangeMode_==RangeMode::Manual){
            ImGui::SetNextItemWidth(110);bool edit=ImGui::DragFloat("Min",&manualMin_,1.f);ImGui::SameLine();ImGui::SetNextItemWidth(110);edit|=ImGui::DragFloat("Max",&manualMax_,1.f);
            if(edit&&manualMax_>manualMin_&&neo2p::core::finiteBits(manualMin_)&&neo2p::core::finiteBits(manualMax_))recolor();
            ImGui::SameLine();if(ImGui::SmallButton("Auto reset")){rangeMode_=method_==0?RangeMode::Union:RangeMode::After;rangeExplicit_=false;recolor();}
            if(!(manualMax_>manualMin_))ImGui::TextColored(warn,"%s",tr("Max must exceed Min","Max は Min より大きくしてください"));
        }
        if(haveTexture_)ImGui::Text("Before [%.5g, %.5g]    After [%.5g, %.5g]",displayedRange_[0].first,displayedRange_[0].second,displayedRange_[1].first,displayedRange_[1].second);
        if(rangeMode_==RangeMode::After){
            if(haveTexture_&&beforeFinite_)ImGui::TextDisabled(tr("Before uses After range: %.1f%% black / %.1f%% white clipped","Before は After 範囲: 黒 %.1f%% / 白 %.1f%% 飽和"),
                100.*beforeLow_/beforeFinite_,100.*beforeHigh_/beforeFinite_);
            else ImGui::TextDisabled("%s",tr("Before uses After range (may clip)","Before は After の範囲で表示（飽和の可能性）"));
            tip("Pixels outside After's displayed interval are clipped to black or white for display only. Select Union or Auto to see more of Before's range.",
                "After の表示範囲外は表示だけ黒・白に飽和します。Before の範囲を広く見るには Union または Auto を選択してください。");
        }
        float z=zoom_;ImGui::SetNextItemWidth(130);if(ImGui::SliderFloat("Zoom",&z,1,16,"%.1fx"))setZoom(z);ImGui::SameLine();if(ImGui::SmallButton("1:1"))resetZoom();
        const double yRatio=pixelYRatio();const bool hasAniso=std::abs(yRatio-1.)>1e-3;
        ImGui::SameLine();
        ImGui::BeginDisabled(!hasAniso);
        ImGui::Checkbox(tr("Line-skip interp (y)","ライン間引き補間 (Y)"),&lineSkipInterp_);
        ImGui::EndDisabled();
        if(hasAniso){
            const auto* r=q_.recording.get();
            const std::string en=fmt("Display only: stretch y to physical pixel pitch (%.2f x %.2f \xC2\xB5m/px, %.2fx) and linearly interpolate between skipped scan lines. Uncheck for raw 1:1 pixels; pixel values, filters, DeepCAD and ROI traces are unchanged.",r->cfg.step[1],r->cfg.step[2],yRatio);
            const std::string ja=fmt("表示のみ: 画素ピッチ（%.2f x %.2f \xC2\xB5m/px、%.2f 倍）に合わせて Y 方向を引き伸ばし、間引いたライン間を線形補間表示します。外すと 1:1 生画素表示。画素値・フィルタ・DeepCAD・ROI 時系列は不変です。",r->cfg.step[1],r->cfg.step[2],yRatio);
            tip(en.c_str(),ja.c_str());
        }else{
            tip("Display only: stretches y and linearly interpolates skipped scan lines when x and y pixel pitches differ (current recording is 1:1 or scale unknown).",
                "表示のみ: X と Y の画素ピッチが異なる記録（ライン間引き等）で Y 方向を実寸比に線形補間表示します（現在の記録は 1:1 またはスケール不明）。");
        }
        const char* navHint="Wheel: zoom | right drag: pan | Space / arrows / Tab";
        gui::sameLineIfFits(ImGui::CalcTextSize(navHint).x);
        ImGui::TextDisabled("%s",navHint);
        bool holdBefore=false;
        if(comparison_==Comparison::Blink){
            ImGui::Button(tr("Hold for Before (Tab)","押している間 Before (Tab)"));holdBefore=ImGui::IsItemActive()||(keys&&ImGui::IsKeyDown(ImGuiKey_Tab));
            ImGui::SameLine();ImGui::TextDisabled("%s",holdBefore?"Before":"After");
        }else if(comparison_==Comparison::Split){ImGui::SetNextItemWidth(140);ImGui::SliderFloat("Split",&split_,.02f,.98f,"%.2f");}
        render();
        const bool staleShown=haveTexture_&&(shownProjection_!=projection_||(shownProjection_==Projection::Frame&&(shownFrame_!=frame_||shownMean_!=average_)));
        const bool showViewBusy=viewJob_&&(viewJob_->projection!=Projection::Frame||ImGui::GetTime()-viewJobStart_>=.25);
        auto showStale=[&](const char* prefixEn,const char* prefixJp){
            if(!staleShown)return;
            ImGui::SameLine();
            if(shownProjection_==Projection::Frame)
                ImGui::TextDisabled("%s%s",prefixEn[0]?tr(prefixEn,prefixJp):"",fmt(tr("Showing previous frame %d (N=%d)","前のフレーム %d を表示 (N=%d)"),result_.begin+shownFrame_,std::min(shownMean_,n-shownFrame_)).c_str());
            else
                ImGui::TextDisabled("%s%s",prefixEn[0]?tr(prefixEn,prefixJp):"",fmt(tr("Showing previous %s projection","前の %s 投影を表示"),projections[int(shownProjection_)]).c_str());
        };
        ImGui::BeginChild("##viewStatus",ImVec2(-1,ImGui::GetFrameHeight()),ImGuiChildFlags_None,ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse);
        if(showViewBusy){
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s",projection_==Projection::Frame?tr("Reading / filtering displayed frame(s)...","表示フレームを読込・処理中..."):tr("Computing full-range projection...","全範囲の投影を計算中..."));
            showStale("\xC2\xB7 ","・");
        }else if(!viewJob_&&viewCanceled_){
            if(ImGui::SmallButton(tr("Recompute image","画像を再計算")))dirty_=true;
            showStale("","");
        }
        ImGui::EndChild();
        const auto avail=ImGui::GetContentRegionAvail();const float gap=ImGui::GetStyle().ItemSpacing.x;
        const int panels=comparison_==Comparison::ThreeUp?3:comparison_==Comparison::Split||comparison_==Comparison::Blink?1:2;
        const float aspect=float(displayAspect());
        const float w=std::max(5.f,std::min((avail.x-(panels-1)*gap)/panels,std::max(10.f,avail.y*.57f)/std::max(1e-4f,aspect))),h=w*aspect;
        hoverX_=hoverY_=-1;
        if(haveTexture_){
            auto show=[&](int i,const char* label,bool split=false){ImGui::BeginGroup();ImGui::TextUnformatted(label);image(i,w,h,split,waitingDeep);ImGui::EndGroup();};
            if(comparison_==Comparison::Split)show(1,"Before | After (split)",true);
            else if(comparison_==Comparison::Blink)show(holdBefore?0:1,holdBefore?"Before":"After");
            else{show(0,"Before");ImGui::SameLine();show(comparison_==Comparison::Residual?2:1,comparison_==Comparison::Residual?"After - Before":"After");
                if(comparison_==Comparison::ThreeUp){ImGui::SameLine();show(2,"After - Before");}}
        }else ImGui::Dummy(ImVec2(w*panels+(panels-1)*gap,h));
        if(comparison_==Comparison::Residual||comparison_==Comparison::ThreeUp)colorbar();
        if(hoverX_>=0&&hoverY_>=0&&haveTexture_){
            const size_t i=size_t(hoverY_)*W_+hoverX_;const float a=displayBefore_[i],b=displayAfter_[i];
            const auto value=[](float v){return neo2p::core::finiteBits(v)?fmt("%.6g",v):std::string("unobserved");};
            ImGui::Text("(%d, %d)  Before %s / After %s / Diff %s",hoverX_,hoverY_,value(a).c_str(),value(b).c_str(),value(b-a).c_str());
        }else ImGui::TextDisabled("%s",tr("Hover image for pixel values","画像にカーソルを合わせて画素値を表示"));
        if(unobserved_&&haveTexture_){ImGui::SameLine();ImGui::TextColored(ImVec4(.8f,.25f,.8f,1),"  %s",tr("Magenta: unobserved (zero support)","紫色: 未観測（支持 0）"));}
        ImGui::SeparatorText("Pixel / circular ROI trace");ImGui::SetNextItemWidth(110);
        if(ImGui::InputInt("ROI radius (px)",&roiRadius_,1,2)){roiRadius_=std::clamp(roiRadius_,0,15);roiDirty_=true;}
        for(int r:{0,2,4}){ImGui::SameLine();if(ImGui::SmallButton(fmt("%d##roi",r).c_str())){roiRadius_=r;roiDirty_=true;}}
        ImGui::SameLine();ImGui::TextDisabled("(%d, %d)",rx_,ry_);trace();
    }
    bool lastTrainingProblem_=false,lastMotionProblem_=false,lastMemoryProblem_=false;
    prep::DeepCadSettings displayDeep_;bool displayDeepValid_=false;
    std::string verifiedFingerprint_,cacheKey_,deepSummary_,deepDetails_;
    prep::DeepCadCacheState cacheState_=prep::DeepCadCacheState::Unknown;double cacheAt_=-10;
    RangeMode rangeMode_=RangeMode::Union;bool rangeExplicit_=false;
    Comparison comparison_=Comparison::SideBySide;Projection projection_=Projection::Frame;
    bool viewCanceled_=false,traceEqual_=false;
    int shownFrame_=0,shownMean_=1;Projection shownProjection_=Projection::Frame;
    double previewMemoryGiB_=4.;bool onDemand_=true,traceCanceled_=false,haveTexture_=false;
    std::unique_ptr<SeriesJob> viewJob_,traceJob_;
    prep::PreviewRequest q_;prep::PreviewResult result_;std::unique_ptr<Job> job_;std::vector<Entry> entries_;
    json joinedIdentity_;std::vector<neo2p::Member> joinedMembers_;std::vector<MemberChoice> memberChoices_;bool sessionMotionMeasure_=true;
    int pick_=0,W_=0,H_=0,T_=0,method_=0,frame_=0,frameAbsolute_=0,average_=1,rx_=-1,ry_=-1,roiRadius_=2;
    gui::ScanPrompt scanPrompt_;
    bool promptNeeded_=true;
    bool pending_=false,ready_=false,playing_=false,dirty_=true,roiDirty_=true,cancelRequested_=false;
    bool fitAfter_=false,residualTrace_=false,unobserved_=false,splitDragging_=false,lineSkipInterp_=true;
    float split_=.5f,manualMin_=0,manualMax_=1,residualScale_=1;
    int hoverX_=-1,hoverY_=-1;
    Range displayedRange_[2]={{0,1},{0,1}};
    size_t beforeFinite_=0,beforeLow_=0,beforeHigh_=0;
    std::vector<float> displayBefore_,displayAfter_,traceDifference_;
    float zoom_=1,cx_=.5f,cy_=.5f;double lastPlay_=0,viewJobStart_=0;
    void drawNoiseWarning(const std::string& s){
        ImGui::PushStyleColor(ImGuiCol_Text,warn);
        ImGui::TextWrapped("%s",gui::pickText(gui::japaneseTooltips(),"WARNING: temporal noise correlation violates Noise2Noise; DeepCAD may be ineffective.","警告: ノイズの時間相関により Noise2Noise の前提が崩れています。DeepCAD が効かない可能性が高いです。"));
        ImGui::TextWrapped("%s",s.c_str());ImGui::PopStyleColor();
    }
    std::vector<int> traceBeforeCount_,traceAfterCount_;
    std::vector<fs::path> sessionPaths_;bool useForExtraction_=false;
    std::vector<float> xs_,traceBefore_,traceAfter_;std::string name_,err_,launchError_,saved_,handedOff_,earlierHandoff_,deepStatus_,deepWarning_,deepNoise_;std::unique_ptr<DeepJob> deepjob_;std::vector<fs::path> workDirs_;fs::path smoke_;int smokePhase_=0;bool smokeTrainingShot_=false,smokeInferOnly_=false;
    gui::Texture tex_[3];gui::ScreenshotButton shot_;
};
}

namespace s2pview {
int runPreprocessWindow(void* inst,const fs::path& path,const std::vector<std::wstring>& args){
    gui::AppOptions o;o.className=L"neo2p_preprocess";o.title=L"neo2p-view: Advanced preprocess";o.width=1500;o.japanese=true;
    std::unique_ptr<PreprocessApp> app;return gui::run(static_cast<HINSTANCE>(inst),o,[&](float){app=std::make_unique<PreprocessApp>(path,args);},[&](float s){app->frame(s);},[&]{app.reset();});
}
}
