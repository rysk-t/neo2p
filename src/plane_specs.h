// neo2p: GPL-3.0-only. A signal plane's index is shared by CLI, GUI and result provenance.
#pragma once
#include <string>
#include <vector>

namespace neo2p {
namespace core::vproc { class Recording; }

// The edges a plane's motion correction leaves out of the detection, as suite2p 1.1.0 crops them (register.py's
// compute_crop; s2p_shared.h's motionMargins): the same at the top and bottom, and at the left and right.
struct MotionMargins {
    bool corrected = false;             // false: no motion correction (0 px), not "not known yet"
    int y = 0, x = 0;                   // the recording's px
    int frames = 0;                     // frames looked at
    int unmeasured = 0;                 // of them: with no clear correlation peak (moved by their neighbours' shifts)
    int outliers = 0;                   //   far from the shifts around them
    int atLimit = 0;                    //   over 95 % of the range searched
    bool every = false;                 // half of the frames or more were one of these: every frame counted
};
struct PlaneSpec {
    std::string name;
    int path = 0, channel = 0;
    bool delayed = false;
    int ycut = 0, xcut = 0;             // the largest shift of any measured frame, block by block (margins given by hand)
    MotionMargins motion;               // (margins taken from the motion correction)
};
// Path-major, limited to the same paths/channels that extraction actually reads.
std::vector<PlaneSpec> planeSpecs(const core::vproc::Recording& r);
} // namespace neo2p
