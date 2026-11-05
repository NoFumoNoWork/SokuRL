#include "RealtimeInput.hpp"
#include <Windows.h>
#include <cstring>
#include <cwchar>

namespace SokuRLBridge {
namespace {
HANDLE handle=nullptr;
RealtimeMapping *mapping=nullptr;
RealtimeQueue queue;
void publish(std::uint64_t frame) {
    if (!mapping) return;
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&mapping->statusSequence));
    mapping->enabled=queue.enabled;mapping->pending=queue.pending();
    mapping->active=queue.active();mapping->completed=queue.completed;
    mapping->remaining=queue.remaining();mapping->stage=queue.stage();mapping->frame=frame;
    MemoryBarrier();
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&mapping->statusSequence));
}
}
bool initializeRealtime() {
    wchar_t name[80]{};
    swprintf_s(name,L"Local\\SokuRLRealtime_%lu",GetCurrentProcessId());
    handle=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(RealtimeMapping),name);
    if (!handle) return false;
    mapping=static_cast<RealtimeMapping *>(MapViewOfFile(handle,FILE_MAP_ALL_ACCESS,0,0,sizeof(RealtimeMapping)));
    if (!mapping) { closeRealtime();return false; }
    std::memset(mapping,0,sizeof(*mapping));
    mapping->magic=REALTIME_MAGIC;mapping->version=REALTIME_VERSION;mapping->size=sizeof(*mapping);
    return true;
}
void closeRealtime() {
    queue.stop();
    if (mapping) UnmapViewOfFile(mapping);
    if (handle) CloseHandle(handle);
    mapping=nullptr;handle=nullptr;
}
void stopRealtime() { queue.stop();publish(mapping ? mapping->frame : 0); }
bool realtimeEnabled() { return queue.enabled; }
void pollRealtime(bool gameplay,bool allowed) {
    if (!mapping) return;
    const auto now=GetTickCount64();
    if (queue.enabled && (!gameplay || !allowed || now-mapping->heartbeat>3000)) queue.stop();
    const auto request=mapping->request;
    MemoryBarrier();
    if (request!=mapping->ack) {
        // Results: 1 accepted, 2 invalid/disabled/full, 3 unsafe state.
        std::uint32_t result=1;
        switch (mapping->operation) {
        case 1:
            if (!gameplay || !allowed || queue.enabled || now-mapping->heartbeat>3000) result=3;
            else { queue.completed=0;queue.enabled=true; }
            break;
        case 2: if (!gameplay || !allowed || !queue.enqueue(mapping->program)) result=2;break;
        case 3: queue.clearPending();break;
        case 4: queue.stop();break;
        case 5: queue.releaseActive();break;
        case 6: if (!gameplay || !allowed || !queue.enqueueInterruptMovement(mapping->program)) result=2;break;
        default: result=2;
        }
        mapping->result=result;MemoryBarrier();mapping->ack=request;
    }
    publish(mapping->frame);
}
LogicalInput realtimeBeforeFrame() { return queue.beforeFrame(); }
void realtimeAfterFrame(std::uint64_t frame) { queue.afterFrame();publish(frame); }
}
