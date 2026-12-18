// The check of the structural checks of a SPIR-V module (vk/pipeline.h, inspect_module), run by
// tests/test_vk_runner.py on modules corrupted on purpose: `bk_vk_module_check <file.spv>` reads the file and checks
// it as a pipeline does before the driver sees the module, and opens no device. Exit 0 for a module that passes; exit
// 1 with one line "bk_vk_module_check: error: <why>" for one that does not.
#include <exception>
#include <iostream>

#include "vk/pipeline.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: bk_vk_module_check <file.spv>\n";
    return 2;
  }
  try {
    bk::vk::inspect_module(bk::vk::read_module_file(argv[1]), "module");
  } catch (const std::exception& error) {
    std::cerr << "bk_vk_module_check: error: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
