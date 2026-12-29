export function interpolateSensorSeries(values, timeStepsSec, targetTimeSec) {
    if (!Array.isArray(values) || values.length === 0) return 0;
    if (!Array.isArray(timeStepsSec) || timeStepsSec.length !== values.length) {
    return values[values.length - 1];
    }
    if (targetTimeSec <= timeStepsSec[0]) return values[0];
    const lastIdx = timeStepsSec.length - 1;
    if (targetTimeSec >= timeStepsSec[lastIdx]) return values[lastIdx];

    for (let i = 0; i < lastIdx; i += 1) {
    const t0 = timeStepsSec[i];
    const t1 = timeStepsSec[i + 1];
    if (targetTimeSec >= t0 && targetTimeSec <= t1) {
        const span = Math.max(t1 - t0, 1e-6);
        const alpha = (targetTimeSec - t0) / span;
      return values[i] + (values[i + 1] - values[i]) * alpha;
    }
    }
    return values[lastIdx];
}

export function getSensorReadout(sensor, timeStepsSec, targetTimeSec) {
    if (!sensor) return null;
    const cleanK = interpolateSensorSeries(
    sensor.temp_clean_k,
    timeStepsSec,
    targetTimeSec
    );
    const noisyK = interpolateSensorSeries(
    sensor.temp_noisy_k,
    timeStepsSec,
    targetTimeSec
    );
    return {
    cleanK,
    noisyK,
    deltaK: noisyK - cleanK,
    };
}