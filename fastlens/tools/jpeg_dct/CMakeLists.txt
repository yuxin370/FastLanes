add_executable(fastlens_jpeg_dct_tool
        jpeg_dct_tool.cpp
)

add_executable(fastlens_block_major_access_tool
        block_major_access_tool.cpp
)

foreach (tool IN ITEMS fastlens_jpeg_dct_tool fastlens_block_major_access_tool)
        target_link_libraries(${tool} PRIVATE fastlens_jpeg_dct_storage)
        target_include_directories(${tool} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
        apply_warnings(${tool})
endforeach ()
