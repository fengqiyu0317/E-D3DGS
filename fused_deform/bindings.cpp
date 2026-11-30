#include <torch/extension.h>

std::vector<at::Tensor> ed3dgs_deform_forward(
    const std::vector<at::Tensor>& base, const at::Tensor& embeddings,
    const std::vector<at::Tensor>& weights, const at::Tensor& frame_bias,
    int64_t branch_mask, int64_t head_mask, double coefficient,
    double delayed_coefficient);
std::vector<int64_t> ed3dgs_deform_resources();
void ed3dgs_deform_into(
    const std::vector<at::Tensor>&, const at::Tensor&, const std::vector<at::Tensor>&,
    const at::Tensor&, int64_t, int64_t, double, double, const std::vector<at::Tensor>&);
std::vector<at::Tensor> ed3dgs_raster_prepare(
    const std::vector<at::Tensor>&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t, int64_t, double, double, int64_t, double);
void ed3dgs_raster_render(const std::vector<at::Tensor>&, const at::Tensor&, const at::Tensor&);
void ed3dgs_mixed_forward(
    const std::vector<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const std::vector<at::Tensor>&, const at::Tensor&, const std::vector<at::Tensor>&,
    const at::Tensor&, const std::vector<at::Tensor>&, int64_t, int64_t, double, double, int64_t, bool,
    int64_t, int64_t, int64_t, const at::Tensor&, bool);
std::vector<int64_t> ed3dgs_mixed_resources(int64_t, int64_t, bool);
std::vector<at::Tensor> ed3dgs_profile_leaves(
    const std::vector<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const std::vector<at::Tensor>&, const at::Tensor&, const std::vector<at::Tensor>&,
    const at::Tensor&, const std::vector<at::Tensor>&, int64_t, int64_t, double, double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &ed3dgs_deform_forward,
          "Inference-only coarse/fine deformation with activated outputs");
    m.def("resources", &ed3dgs_deform_resources);
    m.def("forward_into", &ed3dgs_deform_into);
    m.def("raster_prepare", &ed3dgs_raster_prepare);
    m.def("raster_render", &ed3dgs_raster_render);
    m.def("mixed_forward", &ed3dgs_mixed_forward);
    m.def("mixed_resources", &ed3dgs_mixed_resources,
          pybind11::arg("raster_groups")=1, pybind11::arg("deform_groups")=1,
          pybind11::arg("candidate_aware")=true);
    m.def("profile_leaves", &ed3dgs_profile_leaves);
}
