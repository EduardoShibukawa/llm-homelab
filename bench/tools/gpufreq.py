#!/usr/bin/env python3
"""IDXl: amostra a residência de P-states da GPU (IOReport "GPU Stats"/"GPU Performance States", canal GPUPH)
e a energia da GPU ("Energy Model"), sem sudo. Grava CSV: unix_ms, freq média ativa (MHz), % ativo, potência GPU (W),
residência por estado. Uso: gpufreq.py <out.csv> [interval_ms]"""
import ctypes as C, re, signal, subprocess, sys, time
out = sys.argv[1]; iv = (float(sys.argv[2]) if len(sys.argv) > 2 else 250.0) / 1e3
stop = False
def _h(*_):
    global stop; stop = True
signal.signal(signal.SIGTERM, _h); signal.signal(signal.SIGINT, _h)

cf = C.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
ior = C.cdll.LoadLibrary("/usr/lib/libIOReport.dylib")
vp, u64, i64 = C.c_void_p, C.c_uint64, C.c_int64
cf.CFStringCreateWithCString.restype = vp; cf.CFStringCreateWithCString.argtypes = [vp, C.c_char_p, C.c_uint32]
cf.CFStringGetCString.argtypes = [vp, C.c_char_p, C.c_long, C.c_uint32]
cf.CFDictionaryGetValue.restype = vp; cf.CFDictionaryGetValue.argtypes = [vp, vp]
cf.CFArrayGetCount.restype = C.c_long; cf.CFArrayGetCount.argtypes = [vp]
cf.CFArrayGetValueAtIndex.restype = vp; cf.CFArrayGetValueAtIndex.argtypes = [vp, C.c_long]
cf.CFRelease.argtypes = [vp]
cf.CFDictionaryCreateMutableCopy.restype = vp; cf.CFDictionaryCreateMutableCopy.argtypes = [vp, C.c_long, vp]
for n, r, a in [("IOReportCopyChannelsInGroup", vp, [vp, vp, u64, u64, u64]),
                ("IOReportMergeChannels", None, [vp, vp, vp]),
                ("IOReportCreateSubscription", vp, [vp, vp, C.POINTER(vp), u64, vp]),
                ("IOReportCreateSamples", vp, [vp, vp, vp]),
                ("IOReportCreateSamplesDelta", vp, [vp, vp, vp]),
                ("IOReportChannelGetGroup", vp, [vp]), ("IOReportChannelGetSubGroup", vp, [vp]),
                ("IOReportChannelGetChannelName", vp, [vp]), ("IOReportChannelGetUnitLabel", vp, [vp]),
                ("IOReportStateGetCount", C.c_int32, [vp]), ("IOReportStateGetNameForIndex", vp, [vp, C.c_int32]),
                ("IOReportStateGetResidency", i64, [vp, C.c_int32]), ("IOReportSimpleGetIntegerValue", i64, [vp, C.c_int32])]:
    f = getattr(ior, n); f.restype = r; f.argtypes = a
UTF8 = 0x08000100
def S(s): return cf.CFStringCreateWithCString(None, s.encode(), UTF8)
def P(ref):
    if not ref: return ""
    b = C.create_string_buffer(256); cf.CFStringGetCString(ref, b, 256, UTF8); return b.value.decode()

# tabela de frequências da GPU (pmgr voltage-states9: pares u32 freq Hz, u32 mV)
o = subprocess.run(["ioreg", "-r", "-d", "1", "-n", "pmgr", "-w0", "-l"], capture_output=True, text=True).stdout
hx = re.search(r'"voltage-states9" = <([0-9a-f]+)>', o).group(1)
raw = bytes.fromhex(hx)
freqs = [int.from_bytes(raw[i:i+4], "little") / 1e6 for i in range(0, len(raw), 8)]
freqs = [f for f in freqs if f > 0]

chans = ior.IOReportCopyChannelsInGroup(S("GPU Stats"), S("GPU Performance States"), 0, 0, 0)
energy = ior.IOReportCopyChannelsInGroup(S("Energy Model"), None, 0, 0, 0)
ior.IOReportMergeChannels(chans, energy, None)
mchans = cf.CFDictionaryCreateMutableCopy(None, 0, chans)
subbed = vp()
sub = ior.IOReportCreateSubscription(None, mchans, C.byref(subbed), 0, None)
assert sub, "IOReportCreateSubscription falhou"
KEY = S("IOReportChannels")

def read(delta, dt):
    arr = cf.CFDictionaryGetValue(delta, KEY); n = cf.CFArrayGetCount(arr)
    res = None; gpu_j = 0.0
    for i in range(n):
        ch = cf.CFArrayGetValueAtIndex(arr, i)
        g, sg, name = P(ior.IOReportChannelGetGroup(ch)), P(ior.IOReportChannelGetSubGroup(ch)), P(ior.IOReportChannelGetChannelName(ch))
        if g == "GPU Stats" and name == "GPUPH":
            k = ior.IOReportStateGetCount(ch)
            res = [(P(ior.IOReportStateGetNameForIndex(ch, j)), ior.IOReportStateGetResidency(ch, j)) for j in range(k)]
        elif g == "Energy Model" and name.startswith("GPU Energy"):
            unit = P(ior.IOReportChannelGetUnitLabel(ch)); v = ior.IOReportSimpleGetIntegerValue(ch, 0)
            scale = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}.get(unit, 1e-9); gpu_j += v * scale
    return res, gpu_j / dt

prev = ior.IOReportCreateSamples(sub, subbed, None); tprev = time.time()
hdr = False
with open(out, "w") as f:
    while not stop:
        time.sleep(iv)
        cur = ior.IOReportCreateSamples(sub, subbed, None); t = time.time()
        d = ior.IOReportCreateSamplesDelta(prev, cur, None)
        res, watts = read(d, t - tprev)
        cf.CFRelease(d); cf.CFRelease(prev); prev, tprev = cur, t
        if res is None: continue
        names = [r[0] for r in res]; vals = [r[1] for r in res]
        if not hdr:
            f.write("unix_ms,active_pct,avg_active_mhz,gpu_w," + ",".join(names) + "\n")
            f.write("# freqs_mhz=" + ";".join(f"{x:.0f}" for x in freqs) + "\n"); hdr = True
        tot = sum(vals) or 1
        # estados ativos: os que não são OFF/IDLE/DOWN, em ordem crescente de freq
        act = [(nm, v) for nm, v in res if nm not in ("OFF", "IDLE", "DOWN")]
        av = sum(v for _, v in act)
        mhz = sum(v * freqs[min(j, len(freqs) - 1)] for j, (_, v) in enumerate(act)) / av if av else 0.0
        f.write(f"{t*1e3:.0f},{100*av/tot:.1f},{mhz:.0f},{watts:.2f}," + ",".join(str(v) for v in vals) + "\n"); f.flush()
