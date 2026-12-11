"""Visual perception front-end (report chapter 4).

camera       multi-view RGB-D(+segmentation) rendering, intrinsics K, camera-to-world T_wc  (4.3)
pointcloud   depth back-projection, world transform, multi-view fusion, voxel grid, TSDF   (4.4)
preprocess   depth / plane / statistical / radius filtering, PCA normals, outward orientation (4.5)
shape_model  centroid, extent, surface patches, approach-direction families               (4.6)
grasp_sampler  single-arm 6-DoF parallel-jaw candidates g = (p, R, w, s)                  (4.7)
pairing      bimanual pairing with distance / approach / score / reachability filters      (4.8)
pipeline     scene -> candidates_<scene>.npz + perception bundle                           (4.9-4.10)
visualize    figures 5.5-5.9 (five views, clouds, direction families, 6-DoF candidates)
"""
