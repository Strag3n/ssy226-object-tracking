import numpy as np

from .constants import OUTLIER_DISTANCE_PX, MAX_REJECTIONS_IN_ROW, CAMERA_FX, CAMERA_FY, CAMERA_CX, CAMERA_CY
class KalmanTracker:
    def __init__(self,
                 dt: float = 0.2,
                 process_noise_pos: float = 0.005,
                 process_noise_vel: float = 0.05,
                 measurement_noise: float = 0.02,
                 ):
        self.dt = dt
        self.initialized = False
        self.nr_rejected_in_row=0
        self.nr_total_rejections=0
        self.state = None 
        self.previous_state = None 

        self.x = np.zeros(6)          # state: [x,y,z,vx,vy,vz]
        self.P = np.eye(6) * 1.0      # state covariance

        # Constant-velocity transition: x_k = F x_{k-1}
        self.F = np.eye(6)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # Observe position only
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.Q = np.diag([process_noise_pos[0], process_noise_pos[1], process_noise_pos[2],
                          process_noise_vel[0], process_noise_vel[1], process_noise_vel[2]])
        self.R_base = np.eye(3) * measurement_noise

    def initialize(self, position: np.ndarray) -> None:
        """Seed the filter with a known position; velocity starts at zero."""
        self.x[:3] = position.copy()
        self.x[3:] = 0.0
        self.P = np.eye(6) * 1.0
        self.initialized = True
    
    def set_state(self,state):
        self.previous_state = self.state
        self.state = state 

    def predict(self) -> np.ndarray:
        """Propagate state one timestep forward. Returns predicted position."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:3].copy()

    def update(self, measurement: np.ndarray,
               occlusion_ratio: float = 0.0,
               occlusion_r_scale: float = 5.0) -> np.ndarray:
        R = self.R_base * (1.0 + occlusion_r_scale * occlusion_ratio)
        y = measurement - self.H @ self.x          # innovation

        came_from_full_occ = (self.previous_state == "FULLY_OCCLUDED" and self.state != "FULLY_OCLUDED") #checks if tranistioned from fully occluded to not fully occluded 
        
        
        # get position in pixels u,v 
        # u = fx · (x / z) + cx
        # v = fy · (y / z) + cy

        measured_u = CAMERA_FX * measurement[0]/measurement[2] + CAMERA_CX
        measured_v = CAMERA_FY * measurement[1]/measurement[2] + CAMERA_CY

        predicted_u = CAMERA_FX * self.x[0]/self.x[2] + CAMERA_CX
        predicted_v = CAMERA_FY * self.x[1]/self.x[2] + CAMERA_CY

        px_distance = np.hypot(measured_u-predicted_u, measured_v-predicted_v)
        print(f"pixel distance: {px_distance}")

        if np.linalg.norm(y) > OUTLIER_DISTANCE_PX and not came_from_full_occ: #removes outliers, but not if it comes from fully occluded
            self.nr_rejected_in_row +=1
            self.nr_total_rejections += 1
            if self.nr_rejected_in_row >=MAX_REJECTIONS_IN_ROW:
                self.initialize(measurement) # sets position to measurement, and resets velocity to zero
                print(f"{MAX_REJECTIONS_IN_ROW} rejected outliers in a row, where update step is skipped\nTotal rejections:"
                      f"{self.nr_total_rejections}")
                self.nr_rejected_in_row=0
                return self.x[:3].copy() # returns measured position 
            return self.x[:3].copy() # only returns prediction, skip update, don't want to use outliers 
        self.nr_rejected_in_row=0 

        S = self.H @ self.P @ self.H.T + R         # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)   # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:3].copy()

    def get_position(self) -> np.ndarray:
        return self.x[:3].copy()

    def get_velocity(self) -> np.ndarray:
        return self.x[3:].copy()

    def zero_velocity(self) -> None:
        self.x[3:] = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.x = np.zeros(6)
        self.P = np.eye(6) * 1.0
