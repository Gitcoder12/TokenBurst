cmake_minimum_required(VERSION 3.18)
project(TokenBurst LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TOKENBURST_ENABLE_CUDA "Build with CUDA support" OFF)
option(TOKENBURST_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

function(tokenburst_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${TOKENBURST_WARNINGS_AS_ERRORS}>>:/WX>
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${TOKENBURST_WARNINGS_AS_ERRORS}>>:-Werror>
        )
    endif()
endfunction()

find_package(Threads REQUIRED)

add_library(tokenburst_core STATIC
    src/vocab.cpp
    src/tokenizer.cpp
)
target_include_directories(tokenburst_core PUBLIC src)
target_link_libraries(tokenburst_core PUBLIC Threads::Threads)
tokenburst_apply_warnings(tokenburst_core)

add_executable(burst_cpu
    src/main.cpp
)
target_link_libraries(burst_cpu PRIVATE tokenburst_core)
tokenburst_apply_warnings(burst_cpu)

enable_testing()
add_executable(burst_test
    tests/test_tokenizer.cpp
)
target_link_libraries(burst_test PRIVATE tokenburst_core)
tokenburst_apply_warnings(burst_test)

add_test(NAME tokenizer_tests COMMAND burst_test)
set_tests_properties(tokenizer_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_test(NAME cli_help COMMAND burst_cpu --help)
set_tests_properties(cli_help PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    PASS_REGULAR_EXPRESSION "Usage:"
)

add_test(NAME cli_encode_roundtrip
    COMMAND burst_cpu --vocab data/vocab.json "Tokenburst burns fast, its working."
)
set_tests_properties(cli_encode_roundtrip PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    PASS_REGULAR_EXPRESSION "Decoded: Tokenburst burns fast, its working\\."
)

add_test(NAME cli_encode_json
    COMMAND burst_cpu --vocab data/vocab.json --json "Tokenburst burns fast, its working."
)
set_tests_properties(cli_encode_json PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    PASS_REGULAR_EXPRESSION "\"decoded\":\"Tokenburst burns fast, its working\\.\""
)

add_test(NAME cli_benchmark_json
    COMMAND burst_cpu --vocab data/vocab.json --benchmark 32768 --threads 2 --json
)
set_tests_properties(cli_benchmark_json PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    PASS_REGULAR_EXPRESSION "\"roundtrip_ok\":true"
)

add_test(NAME cli_missing_vocab_arg COMMAND burst_cpu --vocab)
set_tests_properties(cli_missing_vocab_arg PROPERTIES WILL_FAIL TRUE)

add_test(NAME cli_missing_file_arg COMMAND burst_cpu --vocab data/vocab.json --file)
set_tests_properties(cli_missing_file_arg PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    WILL_FAIL TRUE
)

add_test(NAME cli_unknown_flag COMMAND burst_cpu --vocab data/vocab.json --bogus "Token")
set_tests_properties(cli_unknown_flag PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    WILL_FAIL TRUE
)

add_test(NAME cli_directory_input COMMAND burst_cpu --vocab data/vocab.json --file src)
set_tests_properties(cli_directory_input PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    WILL_FAIL TRUE
)

if(TOKENBURST_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    add_executable(burst_gpu
        src/main.cpp
        cuda/kernels.cu
    )
    target_link_libraries(burst_gpu PRIVATE tokenburst_core)
    target_include_directories(burst_gpu PRIVATE cuda)
    target_compile_definitions(burst_gpu PRIVATE TOKENBURST_CUDA=1)
    tokenburst_apply_warnings(burst_gpu)
endif()
