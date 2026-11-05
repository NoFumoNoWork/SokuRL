#pragma once
#include "ControlBlock.hpp"
#include <array>
#include <deque>

namespace SokuRLBridge {
constexpr std::uint32_t REALTIME_MAGIC=0x51495452, REALTIME_VERSION=2, RT_STAGES=256, RT_QUEUE=32;
#pragma pack(push,4)
struct RealtimeStage { LogicalInput keys; std::uint32_t frames; };
struct RealtimeProgram {
    std::uint32_t id, count;
    RealtimeStage stages[RT_STAGES];
};
struct RealtimeMapping {
    std::uint32_t magic, version, size, request, ack, operation, result;
    std::uint64_t heartbeat;
    std::uint32_t statusSequence, enabled, pending, active, completed, remaining, stage;
    std::uint64_t frame;
    RealtimeProgram program;
};
#pragma pack(pop)
static_assert(sizeof(RealtimeMapping)==9296,"Realtime input ABI changed");
static_assert(offsetof(RealtimeMapping,program)==72,"Realtime program offset changed");

// Entire programs are copied at admission, never overwritten by later requests.
class RealtimeQueue {
    std::deque<RealtimeProgram> pending_;
    RealtimeProgram current_{};
    std::uint32_t stage_=0, remaining_=0;
    bool releaseFrame_=false;
public:
    bool enabled=false;
    std::uint32_t completed=0;
    bool enqueue(const RealtimeProgram &p) {
        if (!enabled || !p.id || !p.count || p.count>RT_STAGES || pending_.size()>=RT_QUEUE)
            return false;
        for (std::uint32_t i=0;i<p.count;++i) {
            const auto &s=p.stages[i];
            const auto &k=s.keys;
            const std::int32_t buttons[]={k.a,k.b,k.c,k.d,k.changeCard,k.spellcard};
            if (!s.frames || s.frames>10000 || k.horizontalAxis < -1 || k.horizontalAxis > 1 ||
                k.verticalAxis < -1 || k.verticalAxis > 1) return false;
            for (auto b:buttons) if (b<0 || b>1) return false;
        }
        pending_.push_back(p);return true;
    }
    void clearPending() { pending_.clear(); }
    bool enqueueInterruptMovement(const RealtimeProgram &p) {
        if (!enqueue(p)) return false;
        bool attack=false;
        for (std::uint32_t i=0;i<current_.count;++i) {
            const auto &k=current_.stages[i].keys;
            attack=attack || k.a || k.b || k.c;
        }
        if (current_.id && !attack) releaseActive();
        return true;
    }
    void releaseActive(bool releaseFrame=true) { current_={};stage_=remaining_=0;releaseFrame_=releaseFrame; }
    void stop() { enabled=false;clearPending();releaseActive(false); }
    LogicalInput beforeFrame() {
        if (releaseFrame_) return {};
        if (!current_.id && !pending_.empty()) {
            current_=pending_.front();pending_.pop_front();stage_=0;
            remaining_=current_.stages[0].frames;
        }
        return current_.id ? current_.stages[stage_].keys : LogicalInput{};
    }
    void afterFrame() {
        if (releaseFrame_) { releaseFrame_=false;return; }
        if (!current_.id) return;
        if (--remaining_) return;
        if (++stage_ == current_.count) { completed=current_.id;releaseActive(false); }
        else remaining_=current_.stages[stage_].frames;
    }
    std::uint32_t active() const { return current_.id; }
    std::uint32_t pending() const { return static_cast<std::uint32_t>(pending_.size()); }
    std::uint32_t remaining() const { return remaining_; }
    std::uint32_t stage() const { return stage_; }
};

bool initializeRealtime();
void closeRealtime();
void pollRealtime(bool gameplay, bool allowed);
void stopRealtime();
bool realtimeEnabled();
LogicalInput realtimeBeforeFrame();
void realtimeAfterFrame(std::uint64_t frame);
}
