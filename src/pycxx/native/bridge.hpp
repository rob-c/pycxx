// One exception boundary for every generated C++ call. Only plain C fields cross it.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <typeinfo>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <exception>
#include <memory>
#include <optional>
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

template<class T> std::string dynamic_name(const T &value) {
    const char *mangled = typeid(value).name();
    int status;
    std::unique_ptr<char, decltype(&std::free)> text(
        abi::__cxa_demangle(mangled, nullptr, nullptr, &status), std::free);
    return status == 0 ? text.get() : mangled;
}

// The exception object dies at the catch boundary. Keep the ABI name long enough
// for the caller to copy it, even when the thrown type has no std::exception base.
inline const char *exception_name() noexcept {
    const auto *info = abi::__cxa_current_exception_type();
    if (!info) return nullptr;
    int status = -1;
    std::unique_ptr<char, decltype(&std::free)> name(
        abi::__cxa_demangle(info->name(), nullptr, nullptr, &status), std::free);
    static thread_local char label[1024];
    std::snprintf(label, sizeof(label), "%s", status == 0 ? name.get() : info->name());
    return label;
}

template<class T> bool truth(T &value) {
    if constexpr (requires { static_cast<bool>(value); }) return static_cast<bool>(value);
    else return true;
}

struct Value {
    char kind;
    long long integer;
    unsigned long long natural;
    double real;
    const char *text;
    const Value *children;
};

template<class T> struct Optional : std::false_type {};
template<class T> struct Optional<std::optional<T>> : std::true_type {};

template<class T> T convert(const Value &v);

template<class T, std::size_t... I>
T product(const Value &v, std::index_sequence<I...>) {
    if (v.natural != sizeof...(I))
        throw std::invalid_argument("Incorrect number of elements for the C++ product.");
    return T{convert<std::remove_cv_t<std::tuple_element_t<I, T>>>(v.children[I])...};
}

template<class T> T convert(const Value &v) {
    if constexpr (Optional<T>::value) {
        if (v.kind == 'v') return std::nullopt;
        return convert<typename T::value_type>(v);
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (v.kind == 's') return std::string(v.text, v.natural);
    } else if constexpr (std::is_arithmetic_v<T>) {
        if constexpr (std::is_floating_point_v<T>) {
            if (v.kind == 'f') return static_cast<T>(v.real);
        }
        if (v.kind == 'i' && std::is_signed_v<T> && v.integer >= std::numeric_limits<T>::lowest())
            return static_cast<T>(v.integer);
        if (v.kind == 'u' && v.natural <= std::numeric_limits<T>::max())
            return static_cast<T>(v.natural);
    } else if (v.kind == 'l') {
        if constexpr (requires { std::tuple_size<T>::value; }) {
            return product<T>(v, std::make_index_sequence<std::tuple_size_v<T>>{});
        } else {
            T result;
            if constexpr (requires { result.reserve(0); }) result.reserve(v.natural);
            for (std::size_t i = 0; i < v.natural; ++i)
                result.insert(result.end(), convert<typename T::value_type>(v.children[i]));
            return result;
        }
    }
    throw std::invalid_argument("Invalid STL element type or numeric range.");
}

// The parent frees every unclaimed entry, including when another conversion fails.
struct Children {
    Reply *data;
    std::size_t size;
    explicit Children(std::size_t n): data(new Reply[n]{}), size(n) {}
    ~Children() {
        for (std::size_t i = 0; i < size; ++i)
            if (data[i].release) data[i].release(data[i].address);
        delete[] data;
    }
    static void attach(Reply &out, char kind, std::unique_ptr<Children> children) {
        out.kind = kind;
        out.natural = children->size;
        out.address = children.release();
        out.release = [](const void *p) { delete static_cast<const Children *>(p); };
    }
};

template<class F> void invoke(Reply &out, F &&call);

template<class T> void element(Reply &out, T &&value) {
    invoke(out, [&]() { return std::forward<T>(value); });
}

template<class T, std::size_t... I>
void unpack(Reply &out, T &&value, std::index_sequence<I...>) {
    auto items = std::make_unique<Children>(sizeof...(I));
    (element(items->data[I], std::get<I>(std::forward<T>(value))), ...);
    Children::attach(out, 't', std::move(items));
}

template<class T> void collection(Reply &out, const T &value) {
    auto items = std::make_unique<Children>(value.size());
    std::size_t index = 0;
    for (const auto &v: value) element(items->data[index++], v);
    constexpr char kind = requires { typename T::mapped_type; } ? 'd' :
                          requires { typename T::key_type; } ? 'k' : 'l';
    Children::attach(out, kind, std::move(items));
}

template<class F> void invoke(Reply &out, F &&call) {
    using R = decltype(call());
    using T = std::remove_cvref_t<R>;
    if constexpr (std::is_void_v<T>) {
        call();
        out.kind = 'v';
    } else if constexpr (Optional<T>::value) {
        auto &&item = call();
        if (item) element(out, *std::forward<decltype(item)>(item));
        else out.kind = 'v';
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
    } else if constexpr (requires { std::tuple_size<T>::value; }) {
        unpack(out, call(), std::make_index_sequence<std::tuple_size_v<T>>{});
    } else if constexpr (requires (const T &v) { typename T::value_type; v.begin(); v.end(); v.size(); }) {
        collection(out, call());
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
// Python takes ownership as it consumes each argument. If an earlier conversion
// fails the unconsumed replies are still released when the override unwinds.
struct CallbackInput {
    Reply data{};
    template<class T> explicit CallbackInput(T &value) {
        invoke(data, [&]() -> T& { return value; });
    }
    ~CallbackInput() {
        if (data.release) data.release(data.address);
    }
    CallbackInput(const CallbackInput &) = delete;
    CallbackInput &operator=(const CallbackInput &) = delete;
};
} // namespace pycxx_bridge
