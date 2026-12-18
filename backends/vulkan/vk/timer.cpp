#include "vk/timer.h"

#include <string>

#include "bk/error.h"
#include "vk/context.h"

namespace bk::vk {

double ticks_to_ms(uint64_t t0, uint64_t t1, uint32_t valid_bits, double period_ns) {
  const uint64_t mask = valid_bits >= 64 ? ~uint64_t{0} : (uint64_t{1} << valid_bits) - 1;
  return static_cast<double>((t1 - t0) & mask) * period_ns * 1e-6;
}

Timer::Timer(const Context& context)
    : valid_bits_(context.timestamp_valid_bits()), period_ns_(context.limits().timestampPeriod) {
  ::vk::QueryPoolCreateInfo info{};
  info.queryType = ::vk::QueryType::eTimestamp;
  info.queryCount = 2 * kSubmissions;
  pool_ = ::vk::raii::QueryPool(context.device(), info);
}

void Timer::start(Cmd& cmd) {
  if (started_ == kSubmissions) {
    throw Error("more than " + std::to_string(kSubmissions) +
                " command buffers begun in one run: the timestamp query pool holds two queries for each of " +
                std::to_string(kSubmissions) + " submissions per iteration");
  }
  cmd.timer_slot_ = started_++;
  cmd.buffer_.resetQueryPool(*pool_, 2 * cmd.timer_slot_, 2);
  cmd.buffer_.writeTimestamp(::vk::PipelineStageFlagBits::eTopOfPipe, *pool_, 2 * cmd.timer_slot_);
}

void Timer::stop(Cmd& cmd) {
  if (cmd.timer_slot_ >= started_) throw Error("a command buffer submitted that was not begun in this run");
  cmd.buffer_.writeTimestamp(::vk::PipelineStageFlagBits::eBottomOfPipe, *pool_, 2 * cmd.timer_slot_ + 1);
}

double Timer::elapsed_ms() const {
  if (started_ == 0) return 0.0;
  const uint32_t queries = 2 * started_;
  const auto [result, ticks] =
      pool_.getResults<uint64_t>(0, queries, queries * sizeof(uint64_t), sizeof(uint64_t),
                                 ::vk::QueryResultFlagBits::e64 | ::vk::QueryResultFlagBits::eWait);
  if (result != ::vk::Result::eSuccess) throw Error("vkGetQueryPoolResults returned " + ::vk::to_string(result));
  double sum = 0.0;
  for (uint32_t i = 0; i < queries; i += 2) sum += ticks_to_ms(ticks[i], ticks[i + 1], valid_bits_, period_ns_);
  return sum;
}

}  // namespace bk::vk
