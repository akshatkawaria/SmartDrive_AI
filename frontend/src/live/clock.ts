// Align both motion streams once. Preserve device sample intervals and the
// offset between accelerometer and gyro, even if callbacks arrive in bursts.
export function motionClock(start: number, origin: number) {
  let offset: number | undefined;
  return (timestamp: number, received: number) => {
    if (offset === undefined) {
      const near = (ms: number) => ms >= received - 1000 && ms <= received + 10;
      offset = near(origin + timestamp)
        ? origin - start
        : near(timestamp)
          ? -start
          : received - start - timestamp;
    }
    const elapsed = (timestamp + offset) / 1000;
    if (elapsed < 0 || elapsed > 3660 || elapsed > (received - start + 100) / 1000)
      return null;
    return elapsed;
  };
}
