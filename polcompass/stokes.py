#Stokes parameters, AoP/DoP and azimuth encode/decode. Pure numpy, no torch.
#Channel order is (I0, I45, I90, I135)

import numpy as np

# Index of each polarizer angle within the 4-channel axis.
CHANNEL_ORDER = ("I0", "I45", "I90", "I135")
I0, I45, I90, I135 = 0, 1, 2, 3


def to_stokes(maps):
    #Convert raw intensity maps to Stokes parameters I, Q, U.

    #  Equation 1 of the paper:
    #     I = 1/2 (I0 + I45 + I90 + I135)
    #     Q = I0 - I90
    #     U = I45 - I135
    # The circular term V is negligible for skylight and is not computed.
    
    i0 = maps[..., I0, :, :]
    i45 = maps[..., I45, :, :]
    i90 = maps[..., I90, :, :]
    i135 = maps[..., I135, :, :]
    I = 0.5 * (i0 + i45 + i90 + i135)
    Q = i0 - i90
    U = i45 - i135
    return I, Q, U


def dop(I, Q, U, eps=1e-8):
    #Degree of (linear) polarization = sqrt(Q^2 + U^2) / I.

    #Scale-invariant: multiplying all four raw channels by a constant
    #leaves DoP unchanged
    return np.sqrt(Q ** 2 + U ** 2) / (I + eps)


def aop(Q, U):
    # Angle of polarization in radians, in (-pi/2, pi/2].

    # AoP = 1/2 * arctan2(U, Q). Scale-invariant. Defined modulo 180 deg,
    # so a cyclic colormap is appropriate when displaying it.
    
    return 0.5 * np.arctan2(U, Q)


def stokes_maps(maps):
    I, Q, U = to_stokes(maps)
    return I, Q, U, dop(I, Q, U), aop(Q, U)


def rotate_stokes(Q, U, beta):
    #Rotate the linear-polarization frame by angle ``beta`` (radians).

   # Implements the rotation part of equation 3 of the paper (the I row is
    #unchanged, so it is omitted):

        #Q' =  cos(2 beta) Q + sin(2 beta) U
        #U' = -sin(2 beta) Q + cos(2 beta) U

    # Effect on AoP: AoP' = AoP - beta. So passing ``beta`` equal to each
    # pixel's meridian angle re-references the AoP from the instrument axes to
    # the local meridian, which is the step that reveals the symmetry of the
    # sky pattern. This is also the rotation the analytical baseline will use.

    # ``beta`` may be a scalar or an array broadcastable against Q and U.

    c = np.cos(2.0 * beta)
    s = np.sin(2.0 * beta)
    Qp = c * Q + s * U
    Up = -s * Q + c * U
    return Qp, Up


def aop_global(Q, U, beta):
    """AoP after rotating the frame by ``beta`` (radians). See rotate_stokes."""
    Qp, Up = rotate_stokes(Q, U, beta)
    return aop(Qp, Up)


# ---------------------------------------------------------------------------
# Azimuth label (de)coding
#
# Labels are stored as (cos theta, sin theta) pairs. The column order
# (cos first, sin second) is the standard convention but is also an
# assumption; the sanity check validates it by comparing the decoded
# azimuth histogram against Figure 17 of the paper.
# ---------------------------------------------------------------------------

def decode_azimuth(labels):
    labels = np.asarray(labels)
    return np.arctan2(labels[..., 1], labels[..., 0])


def encode_azimuth(theta):
    theta = np.asarray(theta)
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def angular_error_deg(pred_labels, true_labels):
    #Smallest angle between two (cos, sin) directions, in degrees.
#  is the heading-error metric used
   
   
    a = decode_azimuth(pred_labels)
    b = decode_azimuth(true_labels)
    d = np.abs(a - b)
    d = np.minimum(d, 2.0 * np.pi - d)
    return np.degrees(d)


def meridian_error_deg(pred_labels, true_labels):
    # Angle between two undirected lines (azimuth mod 180 deg), in [0, 90].

    # Treats the sun direction and the anti-sun direction as equivalent, so a
    # pure front/back flip (180 deg azimuth error) counts as zero meridian
    # error. Comparing this against angular_error_deg isolates how much of the
    # total error is meridian-finding failure versus front/back confusion.
   
    d = angular_error_deg(pred_labels, true_labels)
    return np.minimum(d, 180.0 - d)
