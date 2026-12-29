cmake_minimum_required(VERSION 3.16)

project(empqp
    VERSION 1.0.0
    DESCRIPTION "Certified, zero-dependency C99 ABI for the empQP explicit mpQP/mpLP engine"
    HOMEPAGE_URL "https://github.com/lixc21/empqp"
    LANGUAGES C
)

set(EMPQP_VERSION_FULL "1.0.0")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(EMPQP_BUILD_RUST
    "Invoke `cargo build -p empqp-ffi` during CMake configure to produce native artifacts"
    OFF
)
set(EMPQP_CARGO_PROFILE "release" CACHE STRING
    "Cargo build profile used when EMPQP_BUILD_RUST=ON or for default EMPQP_LIB_DIR (release or debug)"
)
set_property(CACHE EMPQP_CARGO_PROFILE PROPERTY STRINGS release debug)

set(EMPQP_LIB_DIR "" CACHE PATH
    "Directory containing pre-built empqp_ffi libraries (defaults to <repo>/target/<EMPQP_CARGO_PROFILE>)"
)
option(EMPQP_BUILD_EXAMPLES
    "Build standalone C99 quickstart example and register CTest"
    ON
)

if(EMPQP_LIB_DIR STREQUAL "")
    if(DEFINED ENV{EMPQP_LIB_DIR} AND NOT "$ENV{EMPQP_LIB_DIR}" STREQUAL "")
        get_filename_component(_empqp_lib_dir "$ENV{EMPQP_LIB_DIR}" ABSOLUTE)
    elseif(DEFINED ENV{CARGO_TARGET_DIR} AND NOT "$ENV{CARGO_TARGET_DIR}" STREQUAL "")
        get_filename_component(_empqp_target_dir "$ENV{CARGO_TARGET_DIR}" ABSOLUTE)
        set(_empqp_lib_dir "${_empqp_target_dir}/${EMPQP_CARGO_PROFILE}")
    else()
        set(_empqp_target_dir "${CMAKE_CURRENT_SOURCE_DIR}/target")
        set(_empqp_lib_dir "${_empqp_target_dir}/${EMPQP_CARGO_PROFILE}")
    endif()
else()
    get_filename_component(_empqp_lib_dir "${EMPQP_LIB_DIR}" ABSOLUTE)
endif()

set(EMPQP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/crates/empqp-ffi/include")
if(NOT EXISTS "${EMPQP_INCLUDE_DIR}/empqp.h")
    message(FATAL_ERROR "empqp C99 header not found at '${EMPQP_INCLUDE_DIR}/empqp.h'")
endif()

# Optional Rust compilation via Cargo
if(EMPQP_BUILD_RUST)
    find_program(EMPQP_CARGO_EXECUTABLE cargo REQUIRED)
    set(_empqp_cargo_args build -p empqp-ffi)
    if(EMPQP_CARGO_PROFILE STREQUAL "release")
        list(APPEND _empqp_cargo_args --release)
    elseif(NOT EMPQP_CARGO_PROFILE STREQUAL "debug")
        message(FATAL_ERROR
            "Unsupported EMPQP_CARGO_PROFILE='${EMPQP_CARGO_PROFILE}' (expected 'release' or 'debug')"
        )
    endif()
    message(STATUS "Building empqp-ffi via Cargo: ${EMPQP_CARGO_EXECUTABLE} ${_empqp_cargo_args}")
    execute_process(
        COMMAND "${EMPQP_CARGO_EXECUTABLE}" ${_empqp_cargo_args}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE _empqp_cargo_rc
    )
    if(NOT _empqp_cargo_rc EQUAL 0)
        message(FATAL_ERROR
            "Cargo build of empqp-ffi failed with exit code ${_empqp_cargo_rc}"
        )
    endif()
endif()

# Platform-specific native artifact names and system link libraries
if(WIN32)
    set(_empqp_shared_name "empqp_ffi.dll")
    if(MSVC)
        set(_empqp_implib_name "empqp_ffi.dll.lib")
        set(_empqp_static_name "empqp_ffi.lib")
    else()
        set(_empqp_implib_name "libempqp_ffi.dll.a")
        set(_empqp_static_name "libempqp_ffi.a")
    endif()
    set(_empqp_shared_sys_libs "")
    set(_empqp_static_sys_libs "ws2_32;bcrypt;userenv;ntdll;advapi32")
    set(EMPQP_PC_LIBS_PRIVATE "-lws2_32 -lbcrypt -luserenv -lntdll -ladvapi32")
elseif(APPLE)
    set(_empqp_shared_name "libempqp_ffi.dylib")
    set(_empqp_implib_name "")
    set(_empqp_static_name "libempqp_ffi.a")
    set(_empqp_shared_sys_libs "m;pthread")
    set(_empqp_static_sys_libs "m;pthread")
    set(EMPQP_PC_LIBS_PRIVATE "-lm -lpthread")
else()
    set(_empqp_shared_name "libempqp_ffi.so")
    set(_empqp_implib_name "")
    set(_empqp_static_name "libempqp_ffi.a")
    set(_empqp_shared_sys_libs "m;dl;pthread")
    set(_empqp_static_sys_libs "m;dl;pthread")
    set(EMPQP_PC_LIBS_PRIVATE "-lm -ldl -lpthread")
endif()

set(_empqp_shared_path "${_empqp_lib_dir}/${_empqp_shared_name}")
set(_empqp_static_path "${_empqp_lib_dir}/${_empqp_static_name}")
if(WIN32)
    set(_empqp_implib_path "${_empqp_lib_dir}/${_empqp_implib_name}")
    if(EXISTS "${_empqp_shared_path}" AND EXISTS "${_empqp_implib_path}")
        set(_empqp_has_shared TRUE)
    else()
        set(_empqp_has_shared FALSE)
    endif()
else()
    set(_empqp_implib_path "")
    if(EXISTS "${_empqp_shared_path}")
        set(_empqp_has_shared TRUE)
    else()
        set(_empqp_has_shared FALSE)
    endif()
endif()

if(EXISTS "${_empqp_static_path}")
    set(_empqp_has_static TRUE)
else()
    set(_empqp_has_static FALSE)
endif()

if(NOT _empqp_has_shared AND NOT _empqp_has_static)
    message(FATAL_ERROR
        "empqp_ffi native libraries were not found in '${_empqp_lib_dir}' "
        "(expected '${_empqp_shared_name}' and/or '${_empqp_static_name}').\n"
        "Build them first or configure one of:\n"
        "  1) cargo build --release -p empqp-ffi\n"
        "  2) cmake ... -DEMPQP_LIB_DIR=/path/to/built/libs\n"
        "  3) cmake ... -DEMPQP_BUILD_RUST=ON"
    )
endif()

# Expose clean imported targets for in-tree and add_subdirectory() consumers
if(_empqp_has_shared AND NOT TARGET empqp::ffi)
    add_library(empqp::ffi SHARED IMPORTED GLOBAL)
    set_target_properties(empqp::ffi PROPERTIES
        IMPORTED_LOCATION "${_empqp_shared_path}"
        INTERFACE_INCLUDE_DIRECTORIES "${EMPQP_INCLUDE_DIR}"
    )
    if(WIN32)
        set_target_properties(empqp::ffi PROPERTIES
            IMPORTED_IMPLIB "${_empqp_implib_path}"
        )
    elseif(UNIX AND NOT APPLE)
        # Match DT_SONAME emitted by crates/empqp-ffi/build.rs for clean ELF DT_NEEDED and RPATH.
        set_target_properties(empqp::ffi PROPERTIES
            IMPORTED_SONAME "libempqp_ffi.so"
        )
    endif()
    if(_empqp_shared_sys_libs)
        set_target_properties(empqp::ffi PROPERTIES
            INTERFACE_LINK_LIBRARIES "${_empqp_shared_sys_libs}"
        )
    endif()
    message(STATUS "empqp::ffi (shared): ${_empqp_shared_path}")
endif()

if(_empqp_has_static AND NOT TARGET empqp::ffi_static)
    add_library(empqp::ffi_static STATIC IMPORTED GLOBAL)
    set_target_properties(empqp::ffi_static PROPERTIES
        IMPORTED_LOCATION "${_empqp_static_path}"
        INTERFACE_INCLUDE_DIRECTORIES "${EMPQP_INCLUDE_DIR}"
    )
    if(_empqp_static_sys_libs)
        set_target_properties(empqp::ffi_static PROPERTIES
            INTERFACE_LINK_LIBRARIES "${_empqp_static_sys_libs}"
        )
    endif()
    message(STATUS "empqp::ffi_static (static): ${_empqp_static_path}")
endif()

# Standalone C99 examples + CTest integration
if(EMPQP_BUILD_EXAMPLES)
    enable_testing()

    function(_empqp_add_c_example target_name src_rel)
        set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")
        if(NOT EXISTS "${_src}")
            message(FATAL_ERROR "C99 example not found at '${_src}'")
        endif()

        add_executable("${target_name}" "${_src}")
        set_target_properties("${target_name}" PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
        )
        if(TARGET empqp::ffi)
            target_link_libraries("${target_name}" PRIVATE empqp::ffi)
        else()
            target_link_libraries("${target_name}" PRIVATE empqp::ffi_static)
        endif()

        if(MSVC)
            target_compile_options("${target_name}" PRIVATE /W4 /WX /D_CRT_SECURE_NO_WARNINGS)
        else()
            target_compile_options("${target_name}" PRIVATE -Wall -Wextra -Werror -pedantic)
        endif()

        if(TARGET empqp::ffi)
            if(WIN32)
                add_custom_command(TARGET "${target_name}" POST_BUILD
                    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                        "${_empqp_shared_path}"
                        "$<TARGET_FILE_DIR:${target_name}>"
                    COMMENT "Copying ${_empqp_shared_name} next to ${target_name}"
                )
            elseif(UNIX)
                set_target_properties("${target_name}" PROPERTIES
                    BUILD_RPATH "${_empqp_lib_dir}"
                )
            endif()
        endif()

        add_test(NAME "${target_name}" COMMAND "${target_name}")
        if(TARGET empqp::ffi)
            if(APPLE)
                if(DEFINED ENV{DYLD_LIBRARY_PATH} AND NOT "$ENV{DYLD_LIBRARY_PATH}" STREQUAL "")
                    set(_empqp_test_dyld "${_empqp_lib_dir}:$ENV{DYLD_LIBRARY_PATH}")
                else()
                    set(_empqp_test_dyld "${_empqp_lib_dir}")
                endif()
                set_tests_properties("${target_name}" PROPERTIES
                    ENVIRONMENT "DYLD_LIBRARY_PATH=${_empqp_test_dyld}"
                )
            elseif(UNIX)
                if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
                    set(_empqp_test_ld "${_empqp_lib_dir}:$ENV{LD_LIBRARY_PATH}")
                else()
                    set(_empqp_test_ld "${_empqp_lib_dir}")
                endif()
                set_tests_properties("${target_name}" PROPERTIES
                    ENVIRONMENT "LD_LIBRARY_PATH=${_empqp_test_ld}"
                )
            endif()
        endif()
    endfunction()

    _empqp_add_c_example(empqp_c_quickstart "examples/c/quickstart.c")
    _empqp_add_c_example(empqp_c_codegen "examples/c/codegen_c99.c")
endif()

# ---------------------------------------------------------------------------
# Standard install rules: header, license, shared/static libraries, CMake config, pkg-config
# ---------------------------------------------------------------------------
install(FILES "${EMPQP_INCLUDE_DIR}/empqp.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/empqp"
    )
endif()

if(_empqp_has_shared)
    if(WIN32)
        install(FILES "${_empqp_shared_path}"
            DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
        install(FILES "${_empqp_implib_path}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    else()
        install(PROGRAMS "${_empqp_shared_path}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    endif()
endif()

if(_empqp_has_static)
    install(FILES "${_empqp_static_path}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
endif()

# Generate relocatable pkg-config file from crates/empqp-ffi/empqp.pc.in
if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(EMPQP_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
else()
    set(EMPQP_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
endif()

if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(EMPQP_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
else()
    set(EMPQP_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
endif()

set(EMPQP_PC_VERSION "${EMPQP_VERSION_FULL}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/crates/empqp-ffi/empqp.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/empqp.pc"
    @ONLY
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/empqp.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

# Generate relocatable CMake package config files (`find_package(empqp)`)
set(_empqp_config_in "${CMAKE_CURRENT_BINARY_DIR}/empqpConfig.cmake.in")
file(WRITE "${_empqp_config_in}" [=[
@PACKAGE_INIT@

set_and_check(EMPQP_INCLUDE_DIR "@PACKAGE_CMAKE_INSTALL_INCLUDEDIR@")
set_and_check(EMPQP_LIB_DIR "@PACKAGE_CMAKE_INSTALL_LIBDIR@")
set(EMPQP_BIN_DIR "@PACKAGE_CMAKE_INSTALL_BINDIR@")
set(EMPQP_VERSION_FULL "@EMPQP_VERSION_FULL@")

set(_empqp_any_target FALSE)

if(WIN32)
    set(_empqp_shared_lib "${EMPQP_BIN_DIR}/empqp_ffi.dll")
    if(EXISTS "${EMPQP_LIB_DIR}/empqp_ffi.dll.lib")
        set(_empqp_shared_implib "${EMPQP_LIB_DIR}/empqp_ffi.dll.lib")
    elseif(EXISTS "${EMPQP_LIB_DIR}/libempqp_ffi.dll.a")
        set(_empqp_shared_implib "${EMPQP_LIB_DIR}/libempqp_ffi.dll.a")
    else()
        set(_empqp_shared_implib "")
    endif()
    if(EXISTS "${EMPQP_LIB_DIR}/empqp_ffi.lib")
        set(_empqp_static_lib "${EMPQP_LIB_DIR}/empqp_ffi.lib")
    else()
        set(_empqp_static_lib "${EMPQP_LIB_DIR}/libempqp_ffi.a")
    endif()
    set(_empqp_shared_sys_libs "")
    set(_empqp_static_sys_libs "ws2_32;bcrypt;userenv;ntdll;advapi32")
elseif(APPLE)
    set(_empqp_shared_lib "${EMPQP_LIB_DIR}/libempqp_ffi.dylib")
    set(_empqp_shared_implib "")
    set(_empqp_static_lib "${EMPQP_LIB_DIR}/libempqp_ffi.a")
    set(_empqp_shared_sys_libs "m;pthread")
    set(_empqp_static_sys_libs "m;pthread")
else()
    set(_empqp_shared_lib "${EMPQP_LIB_DIR}/libempqp_ffi.so")
    set(_empqp_shared_implib "")
    set(_empqp_static_lib "${EMPQP_LIB_DIR}/libempqp_ffi.a")
    set(_empqp_shared_sys_libs "m;dl;pthread")
    set(_empqp_static_sys_libs "m;dl;pthread")
endif()

if(EXISTS "${_empqp_shared_lib}" AND (NOT WIN32 OR EXISTS "${_empqp_shared_implib}"))
    set(_empqp_any_target TRUE)
    if(NOT TARGET empqp::ffi)
        add_library(empqp::ffi SHARED IMPORTED)
        set_target_properties(empqp::ffi PROPERTIES
            IMPORTED_LOCATION "${_empqp_shared_lib}"
            INTERFACE_INCLUDE_DIRECTORIES "${EMPQP_INCLUDE_DIR}"
        )
        if(WIN32)
            set_target_properties(empqp::ffi PROPERTIES
                IMPORTED_IMPLIB "${_empqp_shared_implib}"
            )
        elseif(UNIX AND NOT APPLE)
            set_target_properties(empqp::ffi PROPERTIES
                IMPORTED_SONAME "libempqp_ffi.so"
            )
        endif()
        if(_empqp_shared_sys_libs)
            set_target_properties(empqp::ffi PROPERTIES
                INTERFACE_LINK_LIBRARIES "${_empqp_shared_sys_libs}"
            )
        endif()
    endif()
endif()

if(EXISTS "${_empqp_static_lib}")
    set(_empqp_any_target TRUE)
    if(NOT TARGET empqp::ffi_static)
        add_library(empqp::ffi_static STATIC IMPORTED)
        set_target_properties(empqp::ffi_static PROPERTIES
            IMPORTED_LOCATION "${_empqp_static_lib}"
            INTERFACE_INCLUDE_DIRECTORIES "${EMPQP_INCLUDE_DIR}"
        )
        if(_empqp_static_sys_libs)
            set_target_properties(empqp::ffi_static PROPERTIES
                INTERFACE_LINK_LIBRARIES "${_empqp_static_sys_libs}"
            )
        endif()
    endif()
endif()

if(NOT _empqp_any_target)
    set(empqp_FOUND FALSE)
    set(empqp_NOT_FOUND_MESSAGE
        "No installed empqp_ffi shared or static libraries were found in '${EMPQP_LIB_DIR}'."
    )
endif()

unset(_empqp_any_target)
unset(_empqp_shared_lib)
unset(_empqp_shared_implib)
unset(_empqp_static_lib)
unset(_empqp_shared_sys_libs)
unset(_empqp_static_sys_libs)

check_required_components(empqp)
]=])

configure_package_config_file(
    "${_empqp_config_in}"
    "${CMAKE_CURRENT_BINARY_DIR}/empqpConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/empqp"
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/empqpConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/empqpConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/empqpConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/empqp"
)
