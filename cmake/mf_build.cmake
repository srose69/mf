# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
# Helpers of the build: kernel instances in groups, the format names, and the checks with stamps.

# mf_format(<bsmfW_bB> <W var> <B var>): the width and the block size of a BSMF format name.
function(mf_format name w_var b_var)
  if(NOT name MATCHES "^bsmf([468])_b(8|16|32)$")
    message(FATAL_ERROR "unknown BSMF format '${name}': the formats are bsmf4_b8 ... bsmf8_b32 (widths 4, 6, 8; blocks 8, 16, 32)")
  endif()
  set(${w_var} ${CMAKE_MATCH_1} PARENT_SCOPE)
  set(${b_var} ${CMAKE_MATCH_2} PARENT_SCOPE)
endfunction()

# mf_instance(<group> <file> <source>): writes the source of one kernel instance to the build tree (only when it changed, so an unchanged instance is not compiled
# again) and adds it to the object group mf_<group>. The groups of a weight format (cpu_bsmf4, cuda_bsmf4, ...) are linked by the tests of that format alone.
function(mf_instance group file source)
  set(path ${MF_GEN_DIR}/${file})
  file(CONFIGURE OUTPUT ${path} CONTENT "${source}" @ONLY)
  set_property(GLOBAL APPEND PROPERTY MF_GROUP_${group} ${path})
  get_property(groups GLOBAL PROPERTY MF_GROUPS)
  if(NOT group IN_LIST groups)
    set_property(GLOBAL APPEND PROPERTY MF_GROUPS ${group})
  endif()
endfunction()

# mf_check(<name> COMMAND <command...> DEPENDS <targets and files...> [ENV <NAME=VALUE...>] [WILL_FAIL]): a test of ctest, and a step of the target `check`, which runs
# the command again only when one of its dependencies changed since its last successful run (a stamp file). WILL_FAIL: the command must fail (mutation runs).
# The steps of `check` run in parallel like any build step (the output of a step appears when it ends), and so do the tests of ctest (the presets run them with -j);
# inside a test the cases run in parallel too (tests/support/harness.hpp, harness.py).
# mf_check_target(): the target `check` over every mf_check of the directory (the stamps are outputs of custom commands, which a target sees in its own directory only).
function(mf_check_target)
  get_property(stamps GLOBAL PROPERTY MF_CHECK_STAMPS)
  add_custom_target(check DEPENDS ${stamps})
endfunction()

function(mf_check name)
  cmake_parse_arguments(T "WILL_FAIL" "" "COMMAND;DEPENDS;ENV" ${ARGN})
  set(stamp ${PROJECT_BINARY_DIR}/check/${name}.ok)
  set(cmd ${CMAKE_COMMAND} -E env ${T_ENV} ${T_COMMAND})
  if(T_WILL_FAIL)
    list(JOIN cmd "|" joined)
    set(run ${CMAKE_COMMAND} -DMF_CMD=${joined} -DMF_NAME=${name} -P ${PROJECT_SOURCE_DIR}/cmake/expect_fail.cmake)
  else()
    set(run ${cmd})
  endif()
  add_custom_command(OUTPUT ${stamp}
    COMMAND ${run}
    COMMAND ${CMAKE_COMMAND} -E touch ${stamp}
    DEPENDS ${T_DEPENDS}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    COMMENT "check ${name}"
    VERBATIM)
  set_property(GLOBAL APPEND PROPERTY MF_CHECK_STAMPS ${stamp})
  add_test(NAME ${name} COMMAND ${cmd} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  if(T_WILL_FAIL)
    set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
  endif()
endfunction()
