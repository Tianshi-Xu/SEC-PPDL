cmake_minimum_required(VERSION 3.10)

project(test)

# add_executable(test_HE ${CMAKE_CURRENT_LIST_DIR}/src/test_HE.cpp)
# target_link_libraries(test_HE PUBLIC HE Utils)
add_executable(test_HE ${CMAKE_CURRENT_LIST_DIR}/src/test_HE.cpp)
target_link_libraries(test_HE PUBLIC Model)


if(USE_HE_GPU)
    add_executable(testHEGPU ${CMAKE_CURRENT_LIST_DIR}/src/TestHEGPU.cpp)
    target_link_libraries(testHEGPU PUBLIC HE Datatype)
    add_executable(testFFN ${CMAKE_CURRENT_LIST_DIR}/src/TestFFN.cpp)
    target_link_libraries(testFFN PUBLIC HE Datatype)
endif()


add_executable(test_linear_operator ${CMAKE_CURRENT_LIST_DIR}/src/TestLinearOperator.cpp)
target_link_libraries(test_linear_operator PUBLIC LinearOperator Utils)

add_executable(test_Conv ${CMAKE_CURRENT_LIST_DIR}/src/TestConv.cpp)
target_link_libraries(test_Conv PUBLIC Model)

add_executable(test_matmul ${CMAKE_CURRENT_LIST_DIR}/src/TestMatmul.cpp)
target_link_libraries(test_matmul PUBLIC LinearLayer Model)

add_executable(test_cir_linear ${CMAKE_CURRENT_LIST_DIR}/src/TestCirLinear.cpp)
target_link_libraries(test_cir_linear PUBLIC LinearLayer Model)

add_executable(test_cir_conv ${CMAKE_CURRENT_LIST_DIR}/src/TestCirConv.cpp)
target_link_libraries(test_cir_conv PUBLIC LinearLayer Model)

add_executable(test_ntt ${CMAKE_CURRENT_LIST_DIR}/src/TestNTT.cpp)
target_link_libraries(test_ntt PUBLIC Utils)

# add_executable(test_tensor ${CMAKE_CURRENT_LIST_DIR}/src/test_tensor.cpp)
# target_link_libraries(test_tensor PUBLIC Datatype)

# add_executable(test_relu ${CMAKE_CURRENT_LIST_DIR}/src/TestReLU2.cpp)
# target_link_libraries(test_relu PUBLIC Model)

add_executable(test_fixpoint ${CMAKE_CURRENT_LIST_DIR}/src/TestFixPoint.cpp)
target_link_libraries(test_fixpoint PUBLIC NonlinearOperator)

add_executable(test_face_resnet ${CMAKE_CURRENT_LIST_DIR}/src/TestFaceResNet.cpp)
target_link_libraries(test_face_resnet PUBLIC Model)

add_executable(face_search_demo src/FaceSearchDemo.cpp)
target_link_libraries(face_search_demo PRIVATE Model)

# add_executable(test_resnet ${CMAKE_CURRENT_LIST_DIR}/src/TestResNet.cpp)
# target_link_libraries(test_resnet PUBLIC Model)

# add_executable(test_pool ${CMAKE_CURRENT_LIST_DIR}/src/test_Pool.cpp)
# target_link_libraries(test_pool PUBLIC NonlinearLayer)

# add_executable(test_gelu ${CMAKE_CURRENT_LIST_DIR}/src/TestGeLU.cpp)
# target_link_libraries(test_gelu PUBLIC NonlinearLayer)

# add_executable(test_silu ${CMAKE_CURRENT_LIST_DIR}/src/TestSiLU.cpp)
# target_link_libraries(test_silu PUBLIC NonlinearLayer)

# add_executable(test_division ${CMAKE_CURRENT_LIST_DIR}/src/test_division.cpp)
# target_link_libraries(test_division PUBLIC NonlinearOperator)

if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME face_search_protocol COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/run_face_demo.py --binary $<TARGET_FILE:face_search_demo>
        --checks --no-wan --assets ${CMAKE_BINARY_DIR}/test-results/face-search)
    set_tests_properties(face_search_protocol PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
    add_executable(test_optiencode_conv src/TestOptiEncodeConv.cpp)
    target_link_libraries(test_optiencode_conv PRIVATE LinearLayer)

    function(add_optiencode_test name target)
        add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run_optiencode.py
            --binary $<TARGET_FILE:${target}> --logs ${CMAKE_BINARY_DIR}/test-results/${name} ${ARGN})
        set_tests_properties(${name} PROPERTIES TIMEOUT 650 RUN_SERIAL TRUE)
    endfunction()
    add_test(NAME optiencode_algebra COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/verify_optiencode.py)
    add_optiencode_test(optiencode_conv test_optiencode_conv)
    add_optiencode_test(optiencode_legacy_keys test_optiencode_conv --default-keys 1 --threads 3 --repeat 1)
    add_optiencode_test(optiencode_face test_face_resnet --face --threads 3 --timeout 600)
    add_optiencode_test(cheetah_conv_reference test_optiencode_conv --bench 1 --threads 2 --repeat 1)
    if(USE_HE_GPU)
        add_optiencode_test(optiencode_gpu_conv test_optiencode_conv --gpu 1 --custom 1 --threads 4)
    endif()
endif()
