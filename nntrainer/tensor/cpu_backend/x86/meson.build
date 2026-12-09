simd_interface_x86_headers = [
  'x86_compute_backend.h',
  'avx2_impl.h',
]
simd_interface_x86_sources = [
  'x86_compute_backend.cpp',
]
# x86-simd=none (x86_generic, root meson.build): the same nntrainer::avx2 API
# in plain C++, so nothing in the build needs AVX.
if x86_generic
  simd_interface_x86_sources += 'avx2_impl_generic.cpp'
else
  simd_interface_x86_sources += 'avx2_impl.cpp'
endif

# Note : if we need avx512 support in the future, remove avx2_impl.cpp from the default list
if get_option('enable-fp16')
    simd_interface_x86_sources += 'avx2_impl_fp16.cpp'
    simd_interface_x86_sources += 'x86_compute_backend_fp16.cpp'
endif

foreach s : simd_interface_x86_sources
  nntrainer_sources += meson.current_source_dir() / s
endforeach

foreach h : simd_interface_x86_headers
  nntrainer_headers += meson.current_source_dir() / h
endforeach
