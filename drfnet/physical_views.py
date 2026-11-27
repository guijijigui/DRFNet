"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from typing import Any
import math
import numpy as np
import SimpleITK as sitk
MIN_VIEW_FOREGROUND_VOXELS = 8
RESAMPLE_OUTSIDE_FILL_HU = -1024.0


VIEW_SPECS: tuple[dict[str, Any], ...] = ({'name': 'mask_erode_1mm', 'family': 'contour', 'operation': 'signed_distance_mask_offset', 'value': -1.0, 'unit': 'mm', 'minimum_foreground_voxels': MIN_VIEW_FOREGROUND_VOXELS, 'fallback_policy': 'cap_toward_zero_to_preserve_minimum_foreground', 'interpretation': 'requested 1-mm physical-space contour erosion; deterministically capped toward 0 mm only when the requested erosion would leave fewer than eight foreground voxels'}, {'name': 'mask_dilate_1mm', 'family': 'contour', 'operation': 'signed_distance_mask_offset', 'value': 1.0, 'unit': 'mm', 'interpretation': 'physical-space contour dilation'}, {'name': 'mask_jitter_a_1mm', 'family': 'contour', 'operation': 'smooth_signed_distance_jitter', 'value': 1.0, 'unit': 'mm_max_abs', 'smooth_sigma_mm': 2.0, 'interpretation': 'deterministic smooth boundary perturbation replicate A'}, {'name': 'mask_jitter_b_1mm', 'family': 'contour', 'operation': 'smooth_signed_distance_jitter', 'value': 1.0, 'unit': 'mm_max_abs', 'smooth_sigma_mm': 2.0, 'interpretation': 'deterministic smooth boundary perturbation replicate B'}, {'name': 'translate_pos_0p5mm', 'family': 'grid', 'operation': 'paired_grid_translation', 'value': 0.5, 'unit': 'mm_transform_offset_x', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'paired image/mask voxel-grid interpolation stress'}, {'name': 'translate_neg_0p5mm', 'family': 'grid', 'operation': 'paired_grid_translation', 'value': -0.5, 'unit': 'mm_transform_offset_x', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'paired image/mask voxel-grid interpolation stress'}, {'name': 'rotate_pos_2deg', 'family': 'grid', 'operation': 'paired_grid_rotation', 'value': 2.0, 'unit': 'degree_about_physical_z', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'paired image/mask voxel-grid interpolation stress'}, {'name': 'rotate_neg_2deg', 'family': 'grid', 'operation': 'paired_grid_rotation', 'value': -2.0, 'unit': 'degree_about_physical_z', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'paired image/mask voxel-grid interpolation stress'}, {'name': 'blur_sigma_0p5mm', 'family': 'spatial_frequency', 'operation': 'gaussian_blur', 'value': 0.5, 'unit': 'mm_sigma', 'interpretation': 'spatial-frequency stress; not a true reconstruction-kernel simulation'}, {'name': 'blur_sigma_1mm', 'family': 'spatial_frequency', 'operation': 'gaussian_blur', 'value': 1.0, 'unit': 'mm_sigma', 'interpretation': 'spatial-frequency stress; not a true reconstruction-kernel simulation'}, {'name': 'noise_sigma_5hu', 'family': 'noise', 'operation': 'gaussian_noise', 'value': 5.0, 'unit': 'HU_sigma', 'interpretation': 'deterministic additive image-noise stress'}, {'name': 'noise_sigma_10hu', 'family': 'noise', 'operation': 'gaussian_noise', 'value': 10.0, 'unit': 'HU_sigma', 'interpretation': 'deterministic additive image-noise stress'}, {'name': 'z_degrade_factor_1p5', 'family': 'z_resolution', 'operation': 'antialiased_z_downsample_then_return', 'value': 1.5, 'unit': 'spacing_factor', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'z-resolution degradation; not information recovery'}, {'name': 'z_degrade_factor_2', 'family': 'z_resolution', 'operation': 'antialiased_z_downsample_then_return', 'value': 2.0, 'unit': 'spacing_factor', 'outside_fill_hu': RESAMPLE_OUTSIDE_FILL_HU, 'interpretation': 'z-resolution degradation; not information recovery'})


VIEW_NAMES = tuple((item['name'] for item in VIEW_SPECS))


VIEW_FAMILIES = tuple((item['family'] for item in VIEW_SPECS))


def validate_geometry(image: Any, mask: Any) -> int:
    if image.GetDimension() != 3 or mask.GetDimension() != 3:
        raise RuntimeError('Stage03 physical perturbations require 3D image and mask')
    if image.GetSize() != mask.GetSize():
        raise RuntimeError(f'size mismatch: {image.GetSize()} vs {mask.GetSize()}')
    if not np.allclose(image.GetSpacing(), mask.GetSpacing(), atol=1e-06):
        raise RuntimeError(f'spacing mismatch: {image.GetSpacing()} vs {mask.GetSpacing()}')
    if not np.allclose(image.GetOrigin(), mask.GetOrigin(), atol=0.0001):
        raise RuntimeError(f'origin mismatch: {image.GetOrigin()} vs {mask.GetOrigin()}')
    if not np.allclose(image.GetDirection(), mask.GetDirection(), atol=1e-06):
        raise RuntimeError('direction mismatch')
    mask_array = sitk.GetArrayViewFromImage(mask)
    foreground = int(np.count_nonzero(mask_array != 0))
    if foreground == 0:
        raise RuntimeError('empty tumour mask after nonzero binarization')
    return foreground


def binary_mask(mask: Any) -> Any:
    result = sitk.Cast(mask != 0, sitk.sitkUInt8)
    result.CopyInformation(mask)
    return result


def signed_distance(mask: Any) -> Any:
    return sitk.SignedMaurerDistanceMap(mask, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)


def image_from_array(array: np.ndarray, reference: Any, pixel_id: int) -> Any:
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(reference)
    return sitk.Cast(result, pixel_id)


def ensure_valid_view(image: Any, mask: Any, view_name: str) -> tuple[Any, Any]:
    foreground = validate_geometry(image, mask)
    if foreground < MIN_VIEW_FOREGROUND_VOXELS:
        raise RuntimeError(f'{view_name} leaves only {foreground} mask voxels; cannot extract 3D texture')
    return (image, binary_mask(mask))


def mask_offset_view(image: Any, mask: Any, offset_mm: float, minimum_foreground_voxels: int=MIN_VIEW_FOREGROUND_VOXELS) -> tuple[Any, Any, dict[str, Any]]:
    """Apply a physical signed-distance offset with a deterministic erosion cap.

    A fixed inward offset is not geometrically defined for every small or thin
    tumour.  If the requested erosion would leave too few voxels for the frozen
    3D PyRadiomics pipeline, move the threshold toward zero just far enough to
    retain the minimum.  The requested and applied offsets are returned for QC;
    dilation is never capped.
    """
    if minimum_foreground_voxels < 1:
        raise ValueError('minimum_foreground_voxels must be positive')
    distance_image = signed_distance(mask)
    distances = sitk.GetArrayFromImage(distance_image)
    original = sitk.GetArrayFromImage(mask) != 0
    requested_offset_mm = float(offset_mm)
    applied_offset_mm = requested_offset_mm
    changed = distances <= applied_offset_mm
    if requested_offset_mm <= 0.0:
        changed &= original
    requested_foreground_voxels = int(np.count_nonzero(changed))
    offset_capped = False
    if requested_offset_mm < 0.0 and requested_foreground_voxels < minimum_foreground_voxels:
        inside_distances = np.sort(np.asarray(distances[original], dtype=np.float64), axis=None)
        if inside_distances.size < minimum_foreground_voxels:
            raise RuntimeError(f'original tumour mask has fewer than {minimum_foreground_voxels} foreground voxels')
        applied_offset_mm = min(0.0, float(inside_distances[minimum_foreground_voxels - 1]))
        changed = (distances <= applied_offset_mm) & original
        offset_capped = True
    applied_foreground_voxels = int(np.count_nonzero(changed))
    metadata = {'requested_offset_mm': requested_offset_mm, 'applied_offset_mm': applied_offset_mm, 'offset_capped': offset_capped, 'requested_offset_foreground_voxels': requested_foreground_voxels, 'minimum_foreground_voxels': int(minimum_foreground_voxels), 'applied_offset_foreground_voxels': applied_foreground_voxels}
    return (image, image_from_array(changed.astype(np.uint8), mask, sitk.sitkUInt8), metadata)


def smooth_boundary_jitter_view(image: Any, mask: Any, seed: int, max_abs_mm: float, smooth_sigma_mm: float) -> tuple[Any, Any]:
    distance_image = signed_distance(mask)
    distance_array = np.asarray(sitk.GetArrayViewFromImage(distance_image), dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(distance_array.shape, dtype=np.float32)
    white_image = image_from_array(white, mask, sitk.sitkFloat32)
    smooth_image = sitk.SmoothingRecursiveGaussian(white_image, smooth_sigma_mm)
    smooth = np.asarray(sitk.GetArrayViewFromImage(smooth_image), dtype=np.float32)
    boundary = np.abs(distance_array) <= max(2.0, 3.0 * max_abs_mm)
    scale = float(np.std(smooth[boundary], dtype=np.float64)) if np.any(boundary) else 0.0
    if not np.isfinite(scale) or scale <= 1e-08:
        raise RuntimeError('degenerate random field for smooth boundary jitter')
    displacement = np.clip(smooth / scale * (0.5 * max_abs_mm), -max_abs_mm, max_abs_mm)
    changed = distance_array + displacement <= 0.0
    return (image, image_from_array(changed.astype(np.uint8), mask, sitk.sitkUInt8))


def tumour_centroid(mask: Any) -> tuple[float, float, float]:
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    if not stats.HasLabel(1):
        raise RuntimeError('tumour mask has no label 1')
    return tuple((float(value) for value in stats.GetCentroid(1)))


def resample_pair(image: Any, mask: Any, transform: Any) -> tuple[Any, Any]:
    moved_image = sitk.Resample(image, image, transform, sitk.sitkBSpline, RESAMPLE_OUTSIDE_FILL_HU, sitk.sitkFloat32)
    moved_mask = sitk.Resample(mask, mask, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return (moved_image, moved_mask)


def grid_translation_view(image: Any, mask: Any, offset_mm: float) -> tuple[Any, Any]:
    transform = sitk.TranslationTransform(3)
    transform.SetOffset((float(offset_mm), 0.0, 0.0))
    return resample_pair(image, mask, transform)


def grid_rotation_view(image: Any, mask: Any, degrees: float) -> tuple[Any, Any]:
    transform = sitk.Euler3DTransform()
    transform.SetCenter(tumour_centroid(mask))
    transform.SetRotation(0.0, 0.0, math.radians(float(degrees)))
    return resample_pair(image, mask, transform)


def blur_view(image: Any, mask: Any, sigma_mm: float) -> tuple[Any, Any]:
    float_image = sitk.Cast(image, sitk.sitkFloat32)
    return (sitk.SmoothingRecursiveGaussian(float_image, float(sigma_mm)), mask)


def noise_view(image: Any, mask: Any, seed: int, sigma_hu: float) -> tuple[Any, Any]:
    array = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    noisy = array + rng.normal(0.0, float(sigma_hu), size=array.shape).astype(np.float32)
    return (image_from_array(noisy, image, sitk.sitkFloat32), mask)


def z_resolution_view(image: Any, mask: Any, factor: float) -> tuple[Any, Any]:
    """Anti-alias in z, sample to coarser z spacing, then return to input grid."""
    if factor <= 1.0:
        raise ValueError(f'z degradation factor must exceed one: {factor}')
    spacing = tuple((float(value) for value in image.GetSpacing()))
    size = tuple((int(value) for value in image.GetSize()))
    target_spacing_z = spacing[2] * float(factor)
    target_size_z = max(2, int(math.ceil((size[2] - 1) * spacing[2] / target_spacing_z)) + 1)
    anti_alias_sigma_z = 0.5 * spacing[2] * math.sqrt(float(factor) ** 2 - 1.0)
    float_image = sitk.Cast(image, sitk.sitkFloat32)
    smoothed = sitk.RecursiveGaussian(float_image, sigma=anti_alias_sigma_z, normalizeAcrossScale=False, direction=2, order=0)
    coarse = sitk.Image((size[0], size[1], target_size_z), sitk.sitkFloat32)
    coarse.SetSpacing((spacing[0], spacing[1], target_spacing_z))
    coarse.SetOrigin(image.GetOrigin())
    coarse.SetDirection(image.GetDirection())
    identity = sitk.Transform(3, sitk.sitkIdentity)
    degraded = sitk.Resample(smoothed, coarse, identity, sitk.sitkBSpline, RESAMPLE_OUTSIDE_FILL_HU, sitk.sitkFloat32)
    returned = sitk.Resample(degraded, image, identity, sitk.sitkBSpline, RESAMPLE_OUTSIDE_FILL_HU, sitk.sitkFloat32)
    return (returned, mask)


def materialize_view(image: Any, mask: Any, spec: dict[str, Any], seed: int) -> tuple[Any, Any, dict[str, Any]]:
    operation = spec['operation']
    value = float(spec['value'])
    metadata: dict[str, Any] = {}
    if operation == 'signed_distance_mask_offset':
        (changed_image, changed_mask, metadata) = mask_offset_view(image, mask, value, int(spec.get('minimum_foreground_voxels', MIN_VIEW_FOREGROUND_VOXELS)))
        result = (changed_image, changed_mask)
    elif operation == 'smooth_signed_distance_jitter':
        result = smooth_boundary_jitter_view(image, mask, seed, value, float(spec['smooth_sigma_mm']))
    elif operation == 'paired_grid_translation':
        result = grid_translation_view(image, mask, value)
    elif operation == 'paired_grid_rotation':
        result = grid_rotation_view(image, mask, value)
    elif operation == 'gaussian_blur':
        result = blur_view(image, mask, value)
    elif operation == 'gaussian_noise':
        result = noise_view(image, mask, seed, value)
    elif operation == 'antialiased_z_downsample_then_return':
        result = z_resolution_view(image, mask, value)
    else:
        raise RuntimeError(f'unsupported view operation: {operation}')
    changed_image = result[0]
    if changed_image.GetPixelID() != image.GetPixelID():
        source_dtype = sitk.GetArrayViewFromImage(image).dtype
        if np.issubdtype(source_dtype, np.integer):
            changed_image = sitk.Round(changed_image)
        changed_image = sitk.Cast(changed_image, image.GetPixelID())
        changed_image.CopyInformation(result[0])
    (valid_image, valid_mask) = ensure_valid_view(changed_image, result[1], spec['name'])
    return (valid_image, valid_mask, metadata)
