// neo2p: GPL-3.0-only. Shared native paths for all NPY readers and writers.
#include "npy.h"
#include "run_path.h"

namespace neo2p {
std::filesystem::path npyIoPath(const std::filesystem::path& file,bool writing){
    std::string err;
    if(writing&&!checkRunFile(file,err))return {};
    return ioPath(file);
}
}
