# Copyright © 2026 António Sarmento
# SPDX-License-Identifier: MIT

libpvr_shader_files = files(
  'pvr_copy.cl',
  'pvr_query.cl',
  'pvr_tess.cl',
  'pvr_xfb.cl',
)

libpvr_spv = custom_target(
  'libpvr.spv',
  input : libpvr_shader_files,
  output : 'libpvr.spv',
  command : [
    prog_mesa_clc,
    '-o', '@OUTPUT@', '--depfile', '@DEPFILE@',
    libpvr_shader_files, '--',
    '-I' + join_paths(meson.project_source_root(), 'include'),
    '-I' + join_paths(meson.project_source_root(), 'src/compiler/libcl'),
    '-I' + join_paths(meson.project_source_root(), 'src'),
    '-I' + join_paths(meson.current_source_dir(), '.'),
    cl_args,
  ],
  depfile : 'libpvr.spv.d',
)

pvr_libpoly_programs = custom_target(
  'pvr_libpoly_programs',
  input : [libpvr_spv, pco_usclib_spv],
  output : ['pvr_libpoly_programs.h', 'pvr_libpoly_programs.c'],
  command : [
    prog_pco_clc, '--prefix', 'pvr_libpoly', '--usclib', pco_usclib_spv,
    libpvr_spv, '@OUTPUT@', uscgen_devices,
  ],
  env: ['PCO_DEBUG=no_pred_cf'],
)

idep_pvr_libpoly_programs_headers = declare_dependency(
  sources : [pvr_libpoly_programs[0]],
  include_directories : include_directories('.'),
)

idep_pvr_libpoly_programs = declare_dependency(
  sources : [pvr_libpoly_programs],
  dependencies : idep_pvr_libpoly_programs_headers,
)
