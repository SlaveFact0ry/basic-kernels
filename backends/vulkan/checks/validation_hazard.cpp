// The check of the validation switch (BK_VK_VALIDATION=1, vk/context.h), run by tests/test_vk_info.py: a command
// buffer that fills one buffer and then copies it into another, the copy reading what the fill wrote.
//
//   bk_vk_validation_check hazard    no barrier between the fill and the copy: a read-after-write hazard, which
//                                    synchronisation validation must report (SYNC-HAZARD-READ_AFTER_WRITE)
//   bk_vk_validation_check barrier   a transfer -> transfer barrier between them: nothing to report
//
// Each opens the device as bk_vk does (the same Context and ValidationLog), submits, waits, closes the device and
// exits as bk_vk does: 1 when the layer reported any message ("<n> validation messages above"), 0 otherwise. Without
// BK_VK_VALIDATION=1 the layer is not loaded, nothing is reported and both exit 0.
#include <cstring>
#include <exception>
#include <iostream>

#include "vk/buffer.h"
#include "vk/cmd.h"
#include "vk/context.h"
#include "vk/submit.h"

int main(int argc, char** argv) {
  const bool hazard = argc == 2 && std::strcmp(argv[1], "hazard") == 0;
  if (argc != 2 || (!hazard && std::strcmp(argv[1], "barrier") != 0)) {
    std::cerr << "usage: bk_vk_validation_check hazard|barrier\n";
    return 2;
  }
  bk::vk::ValidationLog log;  // outlives the device
  try {
    {
      const bk::vk::Context context(log);
      bk::vk::Submitter submitter(context);
      const bk::vk::Buffer filled = bk::vk::Buffer::device_local(context, 4096);
      const bk::vk::Buffer copy = bk::vk::Buffer::device_local(context, 4096);
      submitter.run([&](bk::vk::Cmd& cmd) {
        cmd.fill(filled.whole(), 0x3f800000u);
        if (!hazard) {
          cmd.barrier(::vk::PipelineStageFlagBits::eTransfer, ::vk::AccessFlagBits::eTransferWrite,
                      ::vk::PipelineStageFlagBits::eTransfer, ::vk::AccessFlagBits::eTransferRead);
        }
        cmd.copy(filled.whole(), copy.whole());
      });
    }  // the device closed: the messages of its destruction are counted as well
    log.check();
  } catch (const std::exception& error) {
    std::cerr << "bk_vk_validation_check: error: " << error.what() << std::endl;
    return 1;
  }
  return 0;
}
