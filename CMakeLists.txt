cmake_minimum_required(VERSION 3.16)
project(aurora_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(aurora_contracts INTERFACE)
target_include_directories(aurora_contracts INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/core)

enable_testing()
add_executable(test_contracts_engine core/tests/test_contracts_engine.cpp)
target_link_libraries(test_contracts_engine PRIVATE aurora_contracts)
add_test(NAME test_contracts_engine COMMAND test_contracts_engine)

add_executable(test_microbook core/tests/test_microbook.cpp)
target_link_libraries(test_microbook PRIVATE aurora_contracts)
add_test(NAME test_microbook COMMAND test_microbook)

add_executable(test_stochsim core/tests/test_stochsim.cpp)
target_link_libraries(test_stochsim PRIVATE aurora_contracts)
add_test(NAME test_stochsim COMMAND test_stochsim)

add_executable(test_optionforge core/tests/test_optionforge.cpp)
target_link_libraries(test_optionforge PRIVATE aurora_contracts)
add_test(NAME test_optionforge COMMAND test_optionforge)

add_executable(test_statarb core/tests/test_statarb.cpp)
target_link_libraries(test_statarb PRIVATE aurora_contracts)
add_test(NAME test_statarb COMMAND test_statarb)

add_executable(test_unified_state core/tests/test_unified_state.cpp)
target_link_libraries(test_unified_state PRIVATE aurora_contracts)
add_test(NAME test_unified_state COMMAND test_unified_state)

add_executable(test_cross_domain core/tests/test_cross_domain.cpp)
target_link_libraries(test_cross_domain PRIVATE aurora_contracts)
add_test(NAME test_cross_domain COMMAND test_cross_domain)
