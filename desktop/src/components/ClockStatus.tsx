import type { GpuInfo } from "../types";

type ClockData = Pick<GpuInfo, "sm_clock_mhz" | "thermal_slowdown" | "sw_power_cap">;

export function ClockStatus({gpu}: {gpu: ClockData}) {
  const thermal = gpu.thermal_slowdown === true;
  const power = gpu.sw_power_cap === true;
  if (!gpu.sm_clock_mhz && !thermal && !power) return null;
  return <div style={{display:"flex",gap:8,flexWrap:"wrap",alignItems:"baseline",fontSize:12,lineHeight:1.6,marginTop:6}}>
    {!!gpu.sm_clock_mhz && <span style={{color:"var(--ink-secondary)"}}>核心频率 {gpu.sm_clock_mhz} MHz</span>}
    {power && <span style={{color:"var(--ink-secondary)"}}>已达功耗上限</span>}
    {thermal && <span role="status" style={{background:"#fff1db",color:"#833c04",borderRadius:6,padding:"3px 7px",fontWeight:600}}>
      正在因温度降频，请降低负载并检查散热
    </span>}
  </div>;
}
