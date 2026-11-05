#include "RealtimeInput.hpp"
#include <cassert>
#include <iostream>
using namespace SokuRLBridge;
int main() {
    static_assert(sizeof(RealtimeMapping)==9296,"ABI");
    RealtimeQueue q;
    RealtimeProgram a{};a.id=1;a.count=2;
    a.stages[0].keys.b=1;a.stages[0].frames=2;a.stages[1].frames=1;
    auto b=a;b.id=2;b.stages[0].keys.b=0;b.stages[0].keys.c=1;
    assert(!q.enqueue(a));q.enabled=true;
    assert(q.enqueue(a));assert(q.beforeFrame().b==1);q.afterFrame();
    assert(q.enqueue(b));assert(q.active()==1 && q.pending()==1);
    assert(q.beforeFrame().b==1);q.afterFrame();
    assert(q.beforeFrame().b==0);q.afterFrame();assert(q.completed==1);
    assert(q.beforeFrame().c==1 && q.active()==2);q.afterFrame();
    assert(q.enqueue(a));q.clearPending();assert(q.active()==2 && q.pending()==0);
    q.releaseActive();assert(q.beforeFrame().c==0 && q.active()==0);
    for (unsigned i=0;i<RT_QUEUE;++i) assert(q.enqueue(a));
    assert(!q.enqueue(a));q.stop();assert(!q.enabled && q.pending()==0);
    q.enabled=true;a.stages[0].frames=0;assert(!q.enqueue(a));
    RealtimeProgram move{};move.id=10;move.count=1;
    move.stages[0].keys.horizontalAxis=1;move.stages[0].frames=20;
    q.stop();q.enabled=true;
    assert(q.enqueue(move));q.beforeFrame();assert(q.active()==10);
    a.stages[0].frames=2;
    assert(q.enqueueInterruptMovement(a));assert(q.active()==0 && q.pending()==1);
    q.beforeFrame();q.afterFrame();q.beforeFrame();assert(q.active()==1);
    assert(q.enqueueInterruptMovement(b));assert(q.active()==1 && q.pending()==1);
    q.stop();q.enabled=true;assert(q.enqueue(move));q.beforeFrame();
    auto invalid=a;invalid.count=0;
    assert(!q.enqueueInterruptMovement(invalid));assert(q.active()==10);
    std::cout<<"PASS native FIFO, repeated clicks, no replacement, duration, clear, release, capacity, ABI\n";
}
