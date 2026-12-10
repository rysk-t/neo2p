// neo2p: offline processing of two-photon calcium imaging recordings.
// Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).
//
// A Python pickle read into a tree of values and written back (2026-12-10: suite2p's own stat.npy and ops.npy are
// pickles; a suite2p project is opened, edited and given back to suite2p). No Python object is made: a class
// (GLOBAL), a call (REDUCE) and a state (BUILD) are kept as they are, so what is not understood (a numpy dtype, a
// datetime, a key added by a later suite2p) is written back as it was read. numpy's arrays and scalars are understood
// by their shape (asArray, asNumber) and made the same way (makeArray, makeScalar).
#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace neo2p::pickle {

struct Value;
using Ref = std::shared_ptr<Value>;

struct Value {
    enum Kind {
        None, Bool, Int, Long, Float, Str, Bytes,  // Long: an integer beyond 64 bits, its little-endian bytes in s
        List, Tuple, Set, FrozenSet,               // items
        Dict,                                      // items: key, value, key, value, ...
        Global,                                    // s the module, s2 the name
        Reduce,                                    // items: the callable, its arguments (a tuple)
        NewObj                                     // items: the class, its arguments (a tuple)
    };
    Kind kind = None;
    bool b = false;
    int64_t i = 0;
    double f = 0;
    std::string s, s2;
    std::vector<Ref> items;
    Ref state;  // BUILD's argument (an object's state), kept on the object it was given to
};

Ref make(Value::Kind kind);
Ref makeInt(int64_t v);
Ref makeFloat(double v);
Ref makeBool(bool v);
Ref makeStr(const std::string& v);
Ref makeBytes(std::string v);
Ref makeTuple(std::vector<Ref> items);
Ref makeList(std::vector<Ref> items);

// A dict's value by a string key (nullptr: none), and set (replaced where it is, else appended).
Ref get(const Value& dict, const std::string& key);
void set(Value& dict, const std::string& key, Ref value);

// The pickle at p (n bytes) as a tree. False with err: not a pickle, cut short, or an opcode that is not handled.
bool load(const uint8_t* p, size_t n, Ref& root, std::string& err);
// The tree as a pickle (protocol 4 without frames; values in the tree more than once are written once).
std::string dump(const Ref& root);

// numpy's arrays. code: the dtype without its byte order ("f4", "i8", "b1", "O"); raw: the elements' bytes (C order
// unless fortran), objects: an object array's elements.
struct Array {
    std::string code;
    char endian = '<';
    std::vector<int64_t> shape;
    bool fortran = false;
    const std::string* raw = nullptr;
    const std::vector<Ref>* objects = nullptr;
    int64_t count() const {
        int64_t n = 1;
        for (int64_t s : shape) n *= s;
        return n;
    }
};
bool asArray(const Value& v, Array& a);
// A numeric array's elements as doubles in C order. False: an object array, a type or byte order not handled, sizes that
// do not agree.
bool toDoubles(const Array& a, std::vector<double>& out);
// A number: a Python int, float or bool, a numpy scalar, or a numpy array of one element.
bool asNumber(const Value& v, double& out);
bool asString(const Value& v, std::string& out);
// The numbers of a list, a tuple or a numeric array (C order).
bool asNumbers(const Value& v, std::vector<double>& out);

// numpy's values made as a file's own are: the module its arrays are rebuilt from ("numpy.core.multiarray" before
// numpy 2, "numpy._core.multiarray" since) is taken from a tree read from that file.
struct Numpy {
    std::string module = "numpy.core.multiarray";
    void learn(const Value& tree);
    Ref dtype(const std::string& code) const;
    Ref array(const std::string& code, const std::vector<int64_t>& shape, std::string raw) const;
    Ref objects(std::vector<Ref> items) const;  // a 1-D object array
    Ref scalar(const std::string& code, std::string raw) const;
};
template <class T>
std::string bytesOf(const std::vector<T>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}
template <class T>
std::string bytesOf(const T& v) {
    return std::string(reinterpret_cast<const char*>(&v), sizeof(T));
}

// An .npy file of objects (descr '|O'): its shape and the tree of its pickle (an object array: asArray's objects).
bool readObjectNpy(const std::filesystem::path& file, std::vector<int64_t>& shape, Ref& root, std::string& err);
// Written as numpy does (version 1.0 header, descr '|O', then the pickle of the array).
bool writeObjectNpy(const std::filesystem::path& file, const std::vector<int64_t>& shape, const Ref& root, std::string& err);

}  // namespace neo2p::pickle
