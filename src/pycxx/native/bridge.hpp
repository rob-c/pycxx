// One exception boundary for every generated C++ call. Only plain C fields cross it.
#pragma once
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace pycxx_bridge {
struct Reply {
    char kind;
    long long integer;
    unsigned long long natural;
    double real;
    const void *address;
    const char *type;
    void (*release)(const void *);
    char error[768];
};

template<class T> const char *name() {
    constexpr std::string_view text = __PRETTY_FUNCTION__;
    constexpr auto start = text.find("T = ") + 4;
    constexpr auto end = text.find_first_of(";]", start);
    static const std::string result(text.substr(start, end - start));
    return result.c_str();
}

template<class T> void owned(Reply &out, T *object) {
    std::unique_ptr<T> hold(object);
    out.type = name<T>();
    out.kind = 'o';
    out.address = hold.release();
    out.release = [](const void *p) { delete static_cast<const T *>(p); };
}

template<class F> void invoke(Reply &out, F &&call) {
    using R = decltype(call());
    using T = std::remove_cvref_t<R>;
    if constexpr (std::is_void_v<T>) {
        call();
        out.kind = 'v';
    } else if constexpr (std::is_same_v<T, bool>) {
        out.integer = call();
        out.kind = 'b';
    } else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
        static_assert(sizeof(T) <= sizeof(out.integer), "Integer exceeds the bridge width");
        if constexpr (std::is_unsigned_v<T>) {
            out.natural = static_cast<unsigned long long>(call());
            out.kind = 'u';
        } else {
            out.integer = static_cast<long long>(call());
            out.kind = 'i';
        }
    } else if constexpr (std::is_floating_point_v<T>) {
        static_assert(sizeof(T) <= sizeof(double), "Real exceeds the bridge width");
        out.real = call();
        out.kind = 'f';
    } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>) {
        const auto &s = call();
        out.natural = s.size();
        auto data = std::make_unique<char[]>(s.size()+1);
        s.copy(data.get(), s.size());
        out.address = data.release();
        out.release = [](const void *p) { delete[] static_cast<const char *>(p); };
        out.kind = 's';
    } else if constexpr (std::is_pointer_v<T>) {
        out.type = name<std::remove_pointer_t<T>>();
        out.address = call();
        out.kind = 'p';
    } else if constexpr (std::is_lvalue_reference_v<R>) {
        out.type = name<std::remove_reference_t<R>>();
        out.address = std::addressof(call());
        out.kind = 'r';
    } else {
        owned(out, new T(call()));
    }
}
} // namespace pycxx_bridge
