from dataclasses import dataclass


@dataclass(frozen=True)
class Inconel718Config:
    """Physical constants for Inconel 718 gas-turbine blade alloy and thermal domain."""

    # Material properties (Inconel 718)
    thermal_conductivity: float = 11.4  # k [W / (m * K)]
    density: float = 8190.0             # rho [kg / m^3]
    specific_heat: float = 435.0        # c_p [J / (kg * K)]

    # Characteristic scales for non-dimensionalization
    char_length: float = 0.01           # L [m] (1 cm turbine blade wall scale)
    t_max: float = 10.0                 # [s] (10-second transient playback window)

    # Operating boundary temperatures [K]
    t_cool: float = 650.0               # Internal cooling passage air temperature
    t_gas: float = 1350.0               # Hot combustion gas leading-edge temperature
    overheat_threshold_k: float = 1100.0  # Thermal stress / hotspot alert threshold

    @property
    def alpha_physical(self) -> float:
        """True thermal diffusivity alpha = k / (rho * c_p) [m^2 / s]."""
        return self.thermal_conductivity / (self.density * self.specific_heat)

    @property
    def alpha_star(self) -> float:
        """Dimensionless diffusivity alpha* = alpha * t_max / L^2 (~0.32 for Inconel 718)."""
        return (self.alpha_physical * self.t_max) / (self.char_length ** 2)

    def to_physical_temp(self, t_star):
        """Convert normalized temperature T* in [0, 1] back to Kelvin."""
        return self.t_cool + (self.t_gas - self.t_cool) * t_star

    def to_nondim_temp(self, t_kelvin):
        """Convert Kelvin temperature into normalized T* in [0, 1]."""
        return (t_kelvin - self.t_cool) / (self.t_gas - self.t_cool)

    def to_physical_alpha(self, alpha_star):
        """Convert learned dimensionless alpha* back to physical diffusivity [m^2 / s]."""
        return alpha_star * (self.char_length ** 2) / self.t_max

    def to_physical_grad_norm(self, grad_norm_star):
        """Convert dimensionless ||grad* T*|| to physical thermal gradient [K / m]."""
        return ((self.t_gas - self.t_cool) / self.char_length) * grad_norm_star


DEFAULT_CONFIG = Inconel718Config()