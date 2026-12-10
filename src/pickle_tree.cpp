// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

#include "pickle_tree.h"

#include <cstring>
#include <fstream>
#include <unordered_map>

#include "npy.h"
#include "run_path.h"

namespace neo2p::pickle {

Ref make(Value::Kind kind) {
    auto v = std::make_shared<Value>();
    v->kind = kind;
    return v;
}
Ref makeInt(int64_t x) {
    Ref v = make(Value::Int);
    v->i = x;
    return v;
}
Ref makeFloat(double x) {
    Ref v = make(Value::Float);
    v->f = x;
    return v;
}
Ref makeBool(bool x) {
    Ref v = make(Value::Bool);
    v->b = x;
    return v;
}
Ref makeStr(const std::string& x) {
    Ref v = make(Value::Str);
    v->s = x;
    return v;
}
Ref makeBytes(std::string x) {
    Ref v = make(Value::Bytes);
    v->s = std::move(x);
    return v;
}
Ref makeTuple(std::vector<Ref> items) {
    Ref v = make(Value::Tuple);
    v->items = std::move(items);
    return v;
}
Ref makeList(std::vector<Ref> items) {
    Ref v = make(Value::List);
    v->items = std::move(items);
    return v;
}

Ref get(const Value& dict, const std::string& key) {
    if (dict.kind != Value::Dict) return nullptr;
    for (size_t k = 0; k + 1 < dict.items.size(); k += 2)
        if (dict.items[k] && dict.items[k]->kind == Value::Str && dict.items[k]->s == key) return dict.items[k + 1];
    return nullptr;
}
void set(Value& dict, const std::string& key, Ref value) {
    for (size_t k = 0; k + 1 < dict.items.size(); k += 2)
        if (dict.items[k] && dict.items[k]->kind == Value::Str && dict.items[k]->s == key) {
            dict.items[k + 1] = std::move(value);
            return;
        }
    dict.items.push_back(makeStr(key));
    dict.items.push_back(std::move(value));
}

// ---------------------------------------------------------------------------------------------------------- reading
namespace {
struct Reader {
    const uint8_t* p;
    size_t n, at = 0;
    std::vector<Ref> stack;
    std::vector<size_t> marks;
    std::unordered_map<uint64_t, Ref> memo;
    std::string err;

    bool fail(const std::string& why) {
        if (err.empty()) err = "pickle: " + why + " at byte " + std::to_string(at);
        return false;
    }
    bool need(size_t k) { return at + k <= n && at + k >= at ? true : fail("cut short"); }
    template <class T>
    bool num(T& v) {
        if (!need(sizeof(T))) return false;
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return true;
    }
    bool bytes(uint64_t k, std::string& out) {
        if (k > n || !need(size_t(k))) return fail("cut short");
        out.assign(reinterpret_cast<const char*>(p + at), size_t(k));
        at += size_t(k);
        return true;
    }
    bool line(std::string& out) {
        const size_t from = at;
        while (at < n && p[at] != '\n') ++at;
        if (at >= n) return fail("cut short");
        out.assign(reinterpret_cast<const char*>(p + from), at - from);
        ++at;
        return true;
    }
    bool pop(Ref& v) {
        if (stack.empty() || (!marks.empty() && stack.size() <= marks.back())) return fail("empty stack");
        v = std::move(stack.back());
        stack.pop_back();
        return true;
    }
    bool top(Ref& v) {
        if (stack.empty()) return fail("empty stack");
        v = stack.back();
        return true;
    }
    bool sinceMark(std::vector<Ref>& items) {
        if (marks.empty() || marks.back() > stack.size()) return fail("no mark");
        items.assign(stack.begin() + std::ptrdiff_t(marks.back()), stack.end());
        stack.resize(marks.back());
        marks.pop_back();
        return true;
    }
    void pushLong(const std::string& raw) {  // little-endian two's complement
        if (raw.size() <= 8) {
            uint64_t u = raw.empty() || !(uint8_t(raw.back()) & 0x80) ? 0 : ~uint64_t(0);
            std::memcpy(&u, raw.data(), raw.size());
            stack.push_back(makeInt(int64_t(u)));
        } else {
            Ref v = make(Value::Long);
            v->s = raw;
            stack.push_back(v);
        }
    }
    bool run(Ref& root) {
        while (at < n) {
            const uint8_t op = p[at++];
            switch (op) {
            case 0x80: if (!need(1)) return false; ++at; break;                         // PROTO
            case 0x95: if (!need(8)) return false; at += 8; break;                      // FRAME
            case '.': return pop(root);                                                 // STOP
            case 'N': stack.push_back(make(Value::None)); break;
            case 0x88: stack.push_back(makeBool(true)); break;
            case 0x89: stack.push_back(makeBool(false)); break;
            case 'J': { int32_t v; if (!num(v)) return false; stack.push_back(makeInt(v)); break; }
            case 'K': { uint8_t v; if (!num(v)) return false; stack.push_back(makeInt(v)); break; }
            case 'M': { uint16_t v; if (!num(v)) return false; stack.push_back(makeInt(v)); break; }
            case 0x8a: { uint8_t k; std::string raw; if (!num(k) || !bytes(k, raw)) return false; pushLong(raw); break; }
            case 0x8b: { uint32_t k; std::string raw; if (!num(k) || !bytes(k, raw)) return false; pushLong(raw); break; }
            case 'I': {  // INT (text; protocol 0's True and False are "01" and "00")
                std::string s; if (!line(s)) return false;
                if (s == "01" || s == "00") stack.push_back(makeBool(s == "01"));
                else try { stack.push_back(makeInt(std::stoll(s))); } catch (const std::exception&) { return fail("bad INT"); }
                break;
            }
            case 'L': {
                std::string s; if (!line(s)) return false;
                if (!s.empty() && s.back() == 'L') s.pop_back();
                try { stack.push_back(makeInt(std::stoll(s))); } catch (const std::exception&) { return fail("bad LONG"); }
                break;
            }
            case 'G': {
                if (!need(8)) return false;
                uint64_t u = 0;
                for (int k = 0; k < 8; ++k) u = (u << 8) | p[at + size_t(k)];  // big-endian
                at += 8;
                double d; std::memcpy(&d, &u, 8);
                stack.push_back(makeFloat(d));
                break;
            }
            case 'F': {
                std::string s; if (!line(s)) return false;
                try { stack.push_back(makeFloat(std::stod(s))); } catch (const std::exception&) { return fail("bad FLOAT"); }
                break;
            }
            case 0x8c: { uint8_t k; Ref v = make(Value::Str); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case 'X': { uint32_t k; Ref v = make(Value::Str); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case 0x8d: { uint64_t k; Ref v = make(Value::Str); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case 'V': { Ref v = make(Value::Str); if (!line(v->s)) return false; stack.push_back(v); break; }
            case 'C': case 'U': { uint8_t k; Ref v = make(Value::Bytes); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case 'B': case 'T': { uint32_t k; Ref v = make(Value::Bytes); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case 0x8e: case 0x96: { uint64_t k; Ref v = make(Value::Bytes); if (!num(k) || !bytes(k, v->s)) return false; stack.push_back(v); break; }
            case ']': stack.push_back(make(Value::List)); break;
            case ')': stack.push_back(make(Value::Tuple)); break;
            case '}': stack.push_back(make(Value::Dict)); break;
            case 0x8f: stack.push_back(make(Value::Set)); break;
            case '(': marks.push_back(stack.size()); break;
            case '0': { Ref v; if (!pop(v)) return false; break; }
            case '1': { std::vector<Ref> v; if (!sinceMark(v)) return false; break; }
            case '2': { Ref v; if (!top(v)) return false; stack.push_back(v); break; }
            case 'a': {
                Ref v, list; if (!pop(v) || !top(list)) return false;
                if (list->kind != Value::List) return fail("APPEND to a non-list");
                list->items.push_back(v);
                break;
            }
            case 'e': case 0x90: {
                std::vector<Ref> v; Ref list; if (!sinceMark(v) || !top(list)) return false;
                if (list->kind != (op == 'e' ? Value::List : Value::Set)) return fail("APPENDS to a non-list");
                list->items.insert(list->items.end(), v.begin(), v.end());
                break;
            }
            case 's': {
                Ref v, k, dict; if (!pop(v) || !pop(k) || !top(dict)) return false;
                if (dict->kind != Value::Dict) return fail("SETITEM on a non-dict");
                dict->items.push_back(k), dict->items.push_back(v);
                break;
            }
            case 'u': {
                std::vector<Ref> v; Ref dict; if (!sinceMark(v) || !top(dict)) return false;
                if (dict->kind != Value::Dict || v.size() % 2) return fail("SETITEMS on a non-dict");
                dict->items.insert(dict->items.end(), v.begin(), v.end());
                break;
            }
            case 't': case 'l': case 'd': case 0x91: {
                std::vector<Ref> v; if (!sinceMark(v)) return false;
                if (op == 'd' && v.size() % 2) return fail("DICT of an odd count");
                Ref made = make(op == 't' ? Value::Tuple : op == 'l' ? Value::List : op == 'd' ? Value::Dict : Value::FrozenSet);
                made->items = std::move(v);
                stack.push_back(made);
                break;
            }
            case 0x85: case 0x86: case 0x87: {
                const size_t k = size_t(op - 0x84);
                if (stack.size() < k) return fail("empty stack");
                Ref made = make(Value::Tuple);
                made->items.assign(stack.end() - std::ptrdiff_t(k), stack.end());
                stack.resize(stack.size() - k);
                stack.push_back(made);
                break;
            }
            case 'c': {
                Ref v = make(Value::Global);
                if (!line(v->s) || !line(v->s2)) return false;
                stack.push_back(v);
                break;
            }
            case 0x93: {
                Ref name, module; if (!pop(name) || !pop(module)) return false;
                if (name->kind != Value::Str || module->kind != Value::Str) return fail("STACK_GLOBAL of non-strings");
                Ref v = make(Value::Global);
                v->s = module->s, v->s2 = name->s;
                stack.push_back(v);
                break;
            }
            case 'R': case 0x81: {
                Ref args, callable; if (!pop(args) || !pop(callable)) return false;
                Ref v = make(op == 'R' ? Value::Reduce : Value::NewObj);
                v->items = {callable, args};
                stack.push_back(v);
                break;
            }
            case 'b': {
                Ref state, obj; if (!pop(state) || !top(obj)) return false;
                if (obj->state) return fail("an object built twice");
                obj->state = state;
                break;
            }
            case 'q': { uint8_t k; Ref v; if (!num(k) || !top(v)) return false; memo[k] = v; break; }
            case 'r': { uint32_t k; Ref v; if (!num(k) || !top(v)) return false; memo[k] = v; break; }
            case 'p': {
                std::string s; Ref v; if (!line(s) || !top(v)) return false;
                try { memo[std::stoull(s)] = v; } catch (const std::exception&) { return fail("bad PUT"); }
                break;
            }
            case 0x94: { Ref v; if (!top(v)) return false; const uint64_t k = memo.size(); memo[k] = v; break; }
            case 'h': case 'j': case 'g': {
                uint64_t k = 0;
                if (op == 'h') { uint8_t b; if (!num(b)) return false; k = b; }
                else if (op == 'j') { uint32_t b; if (!num(b)) return false; k = b; }
                else {
                    std::string s; if (!line(s)) return false;
                    try { k = std::stoull(s); } catch (const std::exception&) { return fail("bad GET"); }
                }
                const auto it = memo.find(k);
                if (it == memo.end()) return fail("unknown memo");
                stack.push_back(it->second);
                break;
            }
            default: {
                char name[8];
                std::snprintf(name, sizeof name, "0x%02x", unsigned(op));
                --at;
                return fail(std::string("opcode ") + name + " is not handled");
            }
            }
        }
        return fail("no STOP");
    }
};

// ---------------------------------------------------------------------------------------------------------- writing
struct Writer {
    std::string out;
    std::unordered_map<const Value*, int> seen;     // how many times a value is in the tree
    std::unordered_map<const Value*, uint32_t> put; // its memo index once written
    uint32_t next = 0;

    void count(const Ref& v) {
        if (!v) return;
        if (++seen[v.get()] > 1) return;
        for (const Ref& q : v->items) count(q);
        count(v->state);
    }
    void byte(uint8_t b) { out.push_back(char(b)); }
    template <class T>
    void num(T v) { out.append(reinterpret_cast<const char*>(&v), sizeof(T)); }
    void value(const Ref& ref) {
        if (!ref) return byte('N');
        const Value& v = *ref;
        const bool shared = seen[ref.get()] > 1 && v.kind != Value::None && v.kind != Value::Bool && v.kind != Value::Int;
        if (shared) {
            const auto it = put.find(ref.get());
            if (it != put.end()) {
                if (it->second < 256) byte('h'), byte(uint8_t(it->second));
                else byte('j'), num(uint32_t(it->second));
                return;
            }
        }
        const auto remember = [&] {
            if (!shared) return;
            const uint32_t k = next++;
            put[ref.get()] = k;
            if (k < 256) byte('q'), byte(uint8_t(k));
            else byte('r'), num(k);
        };
        switch (v.kind) {
        case Value::None: byte('N'); break;
        case Value::Bool: byte(v.b ? 0x88 : 0x89); break;
        case Value::Int:
            if (v.i >= 0 && v.i < 256) byte('K'), byte(uint8_t(v.i));
            else if (v.i >= 0 && v.i < 65536) byte('M'), num(uint16_t(v.i));
            else if (v.i >= INT32_MIN && v.i <= INT32_MAX) byte('J'), num(int32_t(v.i));
            else byte(0x8a), byte(8), num(v.i);
            break;
        case Value::Long:
            if (v.s.size() < 256) byte(0x8a), byte(uint8_t(v.s.size()));
            else byte(0x8b), num(uint32_t(v.s.size()));
            out += v.s;
            break;
        case Value::Float: {
            uint64_t u; std::memcpy(&u, &v.f, 8);
            byte('G');
            for (int k = 7; k >= 0; --k) byte(uint8_t(u >> (8 * k)));
            break;
        }
        case Value::Str:
            if (v.s.size() <= UINT32_MAX) byte('X'), num(uint32_t(v.s.size()));
            else byte(0x8d), num(uint64_t(v.s.size()));
            out += v.s;
            remember();
            break;
        case Value::Bytes:
            if (v.s.size() < 256) byte('C'), byte(uint8_t(v.s.size()));
            else if (v.s.size() <= UINT32_MAX) byte('B'), num(uint32_t(v.s.size()));
            else byte(0x8e), num(uint64_t(v.s.size()));
            out += v.s;
            remember();
            break;
        case Value::List: case Value::Set: case Value::Dict:
            // (memoized once filled: a tree read from a pickle holds no container inside itself)
            byte(v.kind == Value::List ? ']' : v.kind == Value::Set ? 0x8f : '}');
            if (!v.items.empty()) {
                byte('(');
                for (const Ref& q : v.items) value(q);
                byte(v.kind == Value::List ? 'e' : v.kind == Value::Set ? 0x90 : 'u');
            }
            remember();
            break;
        case Value::Tuple: case Value::FrozenSet:
            if (v.kind == Value::Tuple && v.items.empty()) byte(')');
            else if (v.kind == Value::Tuple && v.items.size() <= 3) {
                for (const Ref& q : v.items) value(q);
                byte(uint8_t(0x84 + v.items.size()));
            } else {
                byte('(');
                for (const Ref& q : v.items) value(q);
                byte(v.kind == Value::Tuple ? 't' : 0x91);
            }
            remember();
            break;
        case Value::Global:
            byte('c');
            out += v.s, byte('\n'), out += v.s2, byte('\n');
            remember();
            break;
        case Value::Reduce: case Value::NewObj:
            value(v.items.size() > 0 ? v.items[0] : nullptr);
            value(v.items.size() > 1 ? v.items[1] : nullptr);
            byte(v.kind == Value::Reduce ? 'R' : 0x81);
            remember();
            break;
        }
        if (v.state) value(v.state), byte('b');
    }
};

bool isGlobal(const Ref& v, const char* name) { return v && v->kind == Value::Global && v->s2 == name; }
bool numpyCore(const std::string& module) { return module == "numpy.core.multiarray" || module == "numpy._core.multiarray"; }

// A dtype (numpy.dtype('f4', False, True) built with (3, '<', ...)): its code and byte order.
bool asDtype(const Ref& v, std::string& code, char& endian) {
    if (!v || v->kind != Value::Reduce || v->items.size() != 2 || !isGlobal(v->items[0], "dtype") || v->items[0]->s != "numpy") return false;
    const Ref& args = v->items[1];
    if (!args || args->kind != Value::Tuple || args->items.empty() || !args->items[0] || args->items[0]->kind != Value::Str) return false;
    code = args->items[0]->s;
    endian = '|';
    if (v->state && v->state->kind == Value::Tuple && v->state->items.size() > 1 && v->state->items[1] && v->state->items[1]->kind == Value::Str &&
        !v->state->items[1]->s.empty())
        endian = v->state->items[1]->s[0];
    if (code.rfind("O", 0) == 0) code = "O";
    return true;
}
template <class T>
void spread(const std::string& raw, size_t n, std::vector<double>& out) {
    out.resize(n);
    for (size_t k = 0; k < n; ++k) {
        T v;
        std::memcpy(&v, raw.data() + k * sizeof(T), sizeof(T));
        out[k] = double(v);
    }
}
bool rawDoubles(const std::string& code, char endian, const std::string& raw, size_t n, std::vector<double>& out) {
    if (endian == '>' && code.size() > 1 && code.substr(1) != "1") return false;  // (a big-endian file: not handled)
    const auto fits = [&](size_t size) { return raw.size() == n * size; };
    if (code == "f4" && fits(4)) return spread<float>(raw, n, out), true;
    if (code == "f8" && fits(8)) return spread<double>(raw, n, out), true;
    if (code == "i1" && fits(1)) return spread<int8_t>(raw, n, out), true;
    if (code == "i2" && fits(2)) return spread<int16_t>(raw, n, out), true;
    if (code == "i4" && fits(4)) return spread<int32_t>(raw, n, out), true;
    if (code == "i8" && fits(8)) return spread<int64_t>(raw, n, out), true;
    if ((code == "u1" || code == "b1") && fits(1)) return spread<uint8_t>(raw, n, out), true;
    if (code == "u2" && fits(2)) return spread<uint16_t>(raw, n, out), true;
    if (code == "u4" && fits(4)) return spread<uint32_t>(raw, n, out), true;
    if (code == "u8" && fits(8)) return spread<uint64_t>(raw, n, out), true;
    return false;
}
}  // namespace

bool load(const uint8_t* p, size_t n, Ref& root, std::string& err) {
    Reader r{p, n};
    if (r.run(root)) return true;
    err = r.err;
    return false;
}

std::string dump(const Ref& root) {
    Writer w;
    w.count(root);
    w.byte(0x80), w.byte(4);
    w.value(root);
    w.byte('.');
    return std::move(w.out);
}

bool asArray(const Value& v, Array& a) {
    if (v.kind != Value::Reduce || v.items.size() != 2 || !v.items[0] || v.items[0]->kind != Value::Global) return false;
    const Value& g = *v.items[0];
    if (numpyCore(g.s) && g.s2 == "_reconstruct") {
        if (!v.state || v.state->kind != Value::Tuple || v.state->items.size() < 5) return false;
        const auto& st = v.state->items;
        if (!st[1] || st[1]->kind != Value::Tuple || !asDtype(st[2], a.code, a.endian) || !st[3] || !st[4]) return false;
        a.shape.clear();
        for (const Ref& d : st[1]->items) {
            if (!d || d->kind != Value::Int || d->i < 0) return false;
            a.shape.push_back(d->i);
        }
        a.fortran = st[3]->kind == Value::Bool ? st[3]->b : st[3]->kind == Value::Int && st[3]->i != 0;
        a.raw = nullptr, a.objects = nullptr;
        if (st[4]->kind == Value::Bytes) a.raw = &st[4]->s;
        else if (st[4]->kind == Value::List) a.objects = &st[4]->items;
        else return false;
        return a.objects ? int64_t(a.objects->size()) == a.count() : true;
    }
    return false;
}

bool toDoubles(const Array& a, std::vector<double>& out) {
    if (!a.raw || a.count() < 0) return false;
    const size_t n = size_t(a.count());
    if (!rawDoubles(a.code, a.endian, *a.raw, n, out)) return false;
    if (a.fortran && a.shape.size() > 1) {  // the first index fastest: put into C order
        std::vector<double> c(n);
        std::vector<int64_t> idx(a.shape.size(), 0);
        for (size_t k = 0; k < n; ++k) {
            size_t f = 0, stride = 1;
            for (size_t d = 0; d < a.shape.size(); ++d) f += size_t(idx[d]) * stride, stride *= size_t(a.shape[d]);
            c[k] = out[f];
            for (size_t d = a.shape.size(); d-- > 0;) {
                if (++idx[d] < a.shape[d]) break;
                idx[d] = 0;
            }
        }
        out.swap(c);
    }
    return true;
}

bool asNumber(const Value& v, double& out) {
    if (v.kind == Value::Int) return out = double(v.i), true;
    if (v.kind == Value::Float) return out = v.f, true;
    if (v.kind == Value::Bool) return out = v.b ? 1 : 0, true;
    if (v.kind == Value::Reduce && v.items.size() == 2 && v.items[0] && v.items[0]->kind == Value::Global && numpyCore(v.items[0]->s) &&
        v.items[0]->s2 == "scalar") {
        const Ref& args = v.items[1];
        std::string code;
        char endian = '|';
        std::vector<double> one;
        if (!args || args->kind != Value::Tuple || args->items.size() != 2 || !asDtype(args->items[0], code, endian) || !args->items[1] ||
            args->items[1]->kind != Value::Bytes || !rawDoubles(code, endian, args->items[1]->s, 1, one))
            return false;
        return out = one[0], true;
    }
    Array a;
    std::vector<double> one;
    if (asArray(v, a) && a.count() == 1 && toDoubles(a, one)) return out = one[0], true;
    return false;
}

bool asString(const Value& v, std::string& out) {
    if (v.kind == Value::Str || v.kind == Value::Bytes) return out = v.s, true;
    return false;
}

bool asNumbers(const Value& v, std::vector<double>& out) {
    out.clear();
    if (v.kind == Value::List || v.kind == Value::Tuple) {
        for (const Ref& q : v.items) {
            double d;
            if (!q || !asNumber(*q, d)) return false;
            out.push_back(d);
        }
        return true;
    }
    Array a;
    return asArray(v, a) && toDoubles(a, out);
}

void Numpy::learn(const Value& tree) {
    if (tree.kind == Value::Global && numpyCore(tree.s)) {
        module = tree.s;
        return;
    }
    for (const Ref& q : tree.items)
        if (q) learn(*q);
    if (tree.state) learn(*tree.state);
}
Ref Numpy::dtype(const std::string& code) const {
    Ref g = make(Value::Global);
    g->s = "numpy", g->s2 = "dtype";
    Ref d = make(Value::Reduce);
    const bool object = code == "O";
    d->items = {g, makeTuple({makeStr(object ? "O8" : code), makeBool(false), makeBool(true)})};
    const bool ordered = !object && code.size() > 1 && code.substr(1) != "1";
    d->state = makeTuple({makeInt(3), makeStr(ordered ? "<" : "|"), make(Value::None), make(Value::None), make(Value::None), makeInt(-1), makeInt(-1),
                          makeInt(object ? 63 : 0)});
    return d;
}
Ref Numpy::array(const std::string& code, const std::vector<int64_t>& shape, std::string raw) const {
    Ref rebuild = make(Value::Global), nd = make(Value::Global);
    rebuild->s = module, rebuild->s2 = "_reconstruct";
    nd->s = "numpy", nd->s2 = "ndarray";
    Ref a = make(Value::Reduce);
    a->items = {rebuild, makeTuple({nd, makeTuple({makeInt(0)}), makeBytes("b")})};
    std::vector<Ref> dims;
    for (int64_t s : shape) dims.push_back(makeInt(s));
    a->state = makeTuple({makeInt(1), makeTuple(std::move(dims)), dtype(code), makeBool(false), makeBytes(std::move(raw))});
    return a;
}
Ref Numpy::objects(std::vector<Ref> items) const {
    Ref a = array("O", {int64_t(items.size())}, {});
    a->state->items[4] = makeList(std::move(items));
    return a;
}
Ref Numpy::scalar(const std::string& code, std::string raw) const {
    Ref g = make(Value::Global);
    g->s = module, g->s2 = "scalar";
    Ref v = make(Value::Reduce);
    v->items = {g, makeTuple({dtype(code), makeBytes(std::move(raw))})};
    return v;
}

bool readObjectNpy(const std::filesystem::path& file, std::vector<int64_t>& shape, Ref& root, std::string& err) {
    std::string descr;
    std::vector<char> data;
    if (!readNpy(file, descr, shape, data)) return err = "Cannot read: " + file.u8string(), false;
    if (descr != "|O" && descr != "O") return err = "Not an array of objects: " + file.u8string(), false;
    if (!load(reinterpret_cast<const uint8_t*>(data.data()), data.size(), root, err)) return err = file.u8string() + ": " + err, false;
    return true;
}

bool writeObjectNpy(const std::filesystem::path& file, const std::vector<int64_t>& shape, const Ref& root, std::string& err) {
    const std::string body = dump(root);
    NpyWriter w;
    if (!w.open(file, "|O", shape) || !w.write(body.data(), body.size()) || !w.close()) return err = "Cannot write: " + file.u8string(), false;
    return true;
}

}  // namespace neo2p::pickle
