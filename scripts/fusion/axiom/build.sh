#!/bin/bash
# Run in the AXIOM staging directory. Never install files outside native/.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$PWD
base=$root/toolchain
if [[ -x $base/usr/bin/x86_64-linux-gnu-g++-13 ]]; then
    export PATH="$base/bin:$base/usr/bin:$PATH" LD_LIBRARY_PATH="$base/usr/lib/x86_64-linux-gnu"
    cxx=x86_64-linux-gnu-g++-13
    extra=(-I"$base/usr/include" -I"$base/usr/include/x86_64-linux-gnu")
    libs=("$base/usr/lib/x86_64-linux-gnu/libpcre2-8.a" "$base/usr/lib/x86_64-linux-gnu/libutf8proc.a" "$base/usr/lib/x86_64-linux-gnu/libcrypto.a")
else
    cxx=${CXX:-g++}
    extra=()
    libs=(-lpcre2-8 -lutf8proc -lcrypto)
fi
rt=${LIBTORCH:-"$root/runtime"}
work=$(mktemp -d "$root/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
"$cxx" -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing \
    -isystem "$rt/include" "${extra[@]}" worker.cpp -o "$work/mio-axiom" \
    -L"$rt/lib" -Wl,--disable-new-dtags,-rpath,'$ORIGIN/runtime/lib' -Wl,-rpath-link,"$rt/lib" \
    -Wl,--no-as-needed -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -Wl,--as-needed \
    "${libs[@]}" -pthread -ldl
LD_LIBRARY_PATH="$rt/lib" ldd "$work/mio-axiom" > "$work/linked"
if grep -Eq 'not found|lib(.*_)?python|site-packages' "$work/linked"; then
    echo "Unresolved native libraries or interpreter dependency" >&2
    exit 1
fi
mv "$work/mio-axiom" "$root/mio-axiom"
echo 'Built and checked native AXIOM worker.'
