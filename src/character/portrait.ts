/**
 * First-pass portrait approximation (millimetres, Nobody head coordinates).
 * This is a manually tuned morph, not a calibrated reconstruction.
 * The original 58-year rest shape and vertex order remain unchanged.
 */
export const CHARACTER_AGE = 24;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Narrow the lower outer face and taper the cheek in the young keyframe.
 * Spatial falloffs keep the lips, eyelids, ears, neck and inner mouth stable.
 */
export function fitYoungPortrait(positions: Float64Array): void {
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    const outer = smooth(24, 44, Math.abs(x));
    const jaw = smooth(-99, -77, y) * (1 - smooth(-45, -14, y));
    const cheek = smooth(-55, -35, y) * (1 - smooth(-12, 9, y));
    const front = smooth(12, 37, z);
    const weight = outer * front;
    positions[i] = x * (1 - weight * (0.085 * jaw + 0.035 * cheek));
  }
}
