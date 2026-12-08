// neo2p: GPL-3.0-only. A signal plane's index is shared by CLI, GUI and result provenance.
#pragma once
#include <string>
#include <vector>

namespace neo2p {
namespace core::vproc { class Recording; }

struct PlaneSpec {
    std::string name;
    int path = 0, channel = 0;
    bool delayed = false;
    int ycut = 0, xcut = 0;
};
// Path-major, limited to the same paths/channels that extraction actually reads.
std::vector<PlaneSpec> planeSpecs(const core::vproc::Recording& r);
} // namespace neo2p
