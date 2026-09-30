#!/bin/sh
# Builds the tessellator for the host and checks its lanes against the
# serial path. Usage: run_tess_lanes.sh [mesa source dir]
set -e
M=${1:-$(cd "$(dirname "$0")/../../../.." && pwd)}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
RI=$(clang -print-resource-dir)/include

clang -x cl -cl-std=cl2.0 -D__OPENCL_VERSION__=200 -DHAVE___BUILTIN_FFS \
	-DHAVE___BUILTIN_CLZ -DNDEBUG -Xclang -finclude-default-header \
	-nostdinc -isystem "$RI" -I"$M/include" -I"$M/src/compiler/libcl" \
	-I"$M/src" -O2 -ffp-contract=off -fno-stack-protector \
	-c "$M/src/poly/cl/test/tess_lanes.cl" -o "$T/tess.o"
clang -O2 -ffp-contract=off -I"$M/include" -I"$M/src" \
	"$M/src/poly/cl/test/tess_lanes.c" "$T/tess.o" -lm -o "$T/tess_lanes"
"$T/tess_lanes"
