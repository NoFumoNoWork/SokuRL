#pragma once
#include <Windows.h>
#include <InputManager.hpp>
#include <cstdio>
#include <cwchar>
#include <cstdint>

namespace SokuRLBridge {
// Explicit bounded diagnostic only. No shared-memory ABI or input mutation.
inline void traceInputIdentity(const char *phase, std::uint64_t frame,
    unsigned segment, int player, const SokuLib::KeyInput *first,
    const SokuLib::KeyInput *second=nullptr, const SokuLib::KeyInput *third=nullptr)
{
    struct Sink {
        HANDLE file=INVALID_HANDLE_VALUE;
        std::uint64_t lastFrame=128;
        Sink() {
            wchar_t directory[MAX_PATH]{};
            const auto length=GetEnvironmentVariableW(L"SOKURL_INPUT_IDENTITY_TRACE",directory,MAX_PATH);
            if (!length || length>=MAX_PATH) return;
            wchar_t limit[16]{};
            if (GetEnvironmentVariableW(L"SOKURL_INPUT_IDENTITY_MAX_FRAME",limit,16)) {
                const auto parsed=_wcstoui64(limit,nullptr,10);
                if (parsed>=1 && parsed<=50000) lastFrame=parsed;
            }
            wchar_t path[MAX_PATH]{};
            if (swprintf_s(path,L"%s\\input-identity-%lu.csv",directory,GetCurrentProcessId())<0) return;
            file=CreateFileW(path,FILE_APPEND_DATA,FILE_SHARE_READ|FILE_SHARE_WRITE,
                nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        }
        ~Sink() { if (file!=INVALID_HANDLE_VALUE) CloseHandle(file); }
    };
    static Sink sink;
    if (sink.file==INVALID_HANDLE_VALUE || frame>sink.lastFrame || player<0 || player>1) return;
    const SokuLib::KeyInput zero{};
    const auto &a=first ? *first : zero;
    const auto &b=second ? *second : zero;
    const auto &c=third ? *third : zero;
    char line[768]{};
    const int length=std::snprintf(line,sizeof(line),
        "%s,%llu,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
        phase,static_cast<unsigned long long>(frame),segment,player,
        a.horizontalAxis,a.verticalAxis,a.a,a.b,a.c,a.d,a.changeCard,a.spellcard,
        b.horizontalAxis,b.verticalAxis,b.a,b.b,b.c,b.d,b.changeCard,b.spellcard,
        c.horizontalAxis,c.verticalAxis,c.a,c.b,c.c,c.d,c.changeCard,c.spellcard);
    if (length>0 && length<static_cast<int>(sizeof(line))) {
        DWORD written=0;
        WriteFile(sink.file,line,length,&written,nullptr);
    }
}
}
