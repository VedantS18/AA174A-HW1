import math
import typing as T

import numpy as np
from numpy import linalg
from scipy.integrate import cumulative_trapezoid  # type: ignore
import matplotlib.pyplot as plt  # type: ignore

from utils import save_dict, maybe_makedirs

class State:
    def __init__(self, x: float, y: float, V: float, th: float) -> None:
        self.x = x
        self.y = y
        self.V = V
        self.th = th

    @property
    def xd(self) -> float:
        return self.V*np.cos(self.th)

    @property
    def yd(self) -> float:
        return self.V*np.sin(self.th)


def compute_traj_coeffs(initial_state: State, final_state: State, tf: float) -> np.ndarray:
    """
    Inputs:
        initial_state (State)
        final_state (State)
        tf (float) final time
    Output:
        coeffs (np.array shape [8]), coefficients on the basis functions

    Hint: Use the np.linalg.solve function.
    """
    ########## Code starts here ##########
    A = np.array([
    [1, 0, 0, 0],
    [1, tf, tf**2, tf**3],
    [0, 1, 0, 0],
    [0, 1, 2*tf, 3*tf**2]
    ])
    xdot0 = initial_state.V * np.cos(initial_state.th)
    ydot0 = initial_state.V * np.sin(initial_state.th)
    xdotf = final_state.V * np.cos(final_state.th)
    ydotf = final_state.V * np.sin(final_state.th)

    bx = np.array([initial_state.x, final_state.x, xdot0, ydotf])
    by = np.array([initial_state.y, final_state.y, ydot0, ydotf])

    cx = np.linalg.solve(A, bx)
    cy = np.linalg.solve(A, by)
    coeffs = np.concatenate((cx, cy))
    ########## Code ends here ##########
    return coeffs

def compute_traj(coeffs: np.ndarray, tf: float, N: int) -> T.Tuple[np.ndarray, np.ndarray]:
    """
    Inputs:
        coeffs (np.array shape [8]), coefficients on the basis functions
        tf (float) final_time
        N (int) number of points
    Output:
        t (np.array shape [N]) evenly spaced time points from 0 to tf
        traj (np.array shape [N,7]), N points along the trajectory, from t=0
            to t=tf, evenly spaced in time
    """
    t = np.linspace(0, tf, N) # generate evenly spaced points from 0 to tf
    traj = np.zeros((N, 7))
    ########## Code starts here ##########
    x1, x2, x3, x4, y1, y2, y3, y4 = coeffs
    x = x1 + x2*t + x3*t**2 + x4*t**3
    y = y1 + y2*t + y3*t**2 + y4*t**3
    xdot = x2 + 2*x3*t + 3*x4*t**2
    ydot = y2 + 2*y3*t + 3*y4*t**2
    xddot = 2*x3 + 6*x4*t
    yddot = 2*y3 + 6*y4*t
    th = np.arctan2(ydot, xdot)
    traj[:,0] = x
    traj[:, 1] = y
    traj[:, 2] = th
    traj[:, 3] = xdot
    traj[:, 4] = ydot
    traj[:, 5] = xddot
    traj[:, 6] = yddot
    ########## Code ends here ##########

    return t, traj

def compute_controls(traj: np.ndarray) -> T.Tuple[np.ndarray, np.ndarray]:
    """
    Input:
        traj (np.array shape [N,7])
    Outputs:
        V (np.array shape [N]) V at each point of traj
        om (np.array shape [N]) om at each point of traj
    """
    ########## Code starts here ##########
    xdot = traj[:, 3]
    ydot = traj[:, 4]
    xddot = traj[:, 5]
    yddot = traj[:, 6]
    th = traj[:, 2]
    V = np.sqrt(xdot**2 + ydot**2)
    om = (np.cos(th) * yddot-np.sin(th)*xddot) / V
    ########## Code ends here ##########

    return V, om

if __name__ == "__main__":
    # Constants
    tf = 25.

    # time
    dt = 0.005
    N = int(tf/dt)+1
    t = dt*np.array(range(N))

    # Initial conditions
    s_0 = State(x=0, y=0, V=0.5, th=-np.pi/2)

    # Final conditions
    s_f = State(x=5, y=5, V=0.5, th=-np.pi/2)

    coeffs = compute_traj_coeffs(initial_state=s_0, final_state=s_f, tf=tf)
    t, traj = compute_traj(coeffs=coeffs, tf=tf, N=N)
    V,om = compute_controls(traj=traj)

    maybe_makedirs('plots')

    # Plots
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(traj[:,0], traj[:,1], 'k-',linewidth=2)
    plt.grid(True)
    plt.plot(s_0.x, s_0.y, 'go', markerfacecolor='green', markersize=15)
    plt.plot(s_f.x, s_f.y, 'ro', markerfacecolor='red', markersize=15)
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.title("Path (position)")
    plt.axis([-1, 6, -1, 6])

    ax = plt.subplot(1, 2, 2)
    plt.plot(t, V, linewidth=2)
    plt.plot(t, om, linewidth=2)
    plt.grid(True)
    plt.xlabel('Time [s]')
    plt.legend(['V [m/s]', '$\omega$ [rad/s]'], loc="best")
    plt.title('Original Control Input')
    plt.tight_layout()

    plt.savefig("plots/differential_flatness.png")
    plt.show()
