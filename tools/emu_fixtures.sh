#!/bin/sh
# Rebuilds the code-object fixtures of tests/test_emu_codeobject.py from
# their .s (needs llvm-mc and ld.lld, which CI does not have: the built
# objects are committed).
set -e
cd "$(dirname "$0")/../tests/data/emu"
for f in globals; do
  llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj "$f.s" -o "/tmp/$f.o"
  ld.lld -shared "/tmp/$f.o" -o "$f.co"
  rm "/tmp/$f.o"
done
