from typing import List, Sequence

from .models import BoundingBox, GrayImage


def _image_height(image: GrayImage) -> int:
    return len(image)


def _image_width(image: GrayImage) -> int:
    if len(image) == 0:
        return 0
    return len(image[0])


def resize_gray_image(image: GrayImage, target_width: int, target_height: int) -> List[List[int]]:
    source_height = _image_height(image)
    source_width = _image_width(image)
    if source_height == 0 or source_width == 0:
        return [[0 for _ in range(target_width)] for _ in range(target_height)]

    resized: List[List[int]] = []
    for target_y in range(target_height):
        source_y = min(source_height - 1, int(target_y * source_height / target_height))
        row: List[int] = []
        for target_x in range(target_width):
            source_x = min(source_width - 1, int(target_x * source_width / target_width))
            row.append(int(image[source_y][source_x]))
        resized.append(row)
    return resized


def mouth_region(width: int, height: int) -> BoundingBox:
    x = int(width * 0.2)
    y = int(height * 0.55)
    region_width = max(1, int(width * 0.6))
    region_height = max(1, int(height * 0.3))
    return BoundingBox(x=x, y=y, width=region_width, height=region_height)


def full_frame_region(width: int, height: int) -> BoundingBox:
    return BoundingBox(x=0, y=0, width=max(1, width), height=max(1, height))


def mean_absolute_difference(
    previous_image: Sequence[Sequence[int]],
    current_image: Sequence[Sequence[int]],
    region: BoundingBox,
) -> float:
    total_difference = 0.0
    total_pixels = 0
    x_end = region.x + region.width
    y_end = region.y + region.height
    for y in range(region.y, y_end):
        for x in range(region.x, x_end):
            total_difference += abs(int(previous_image[y][x]) - int(current_image[y][x]))
            total_pixels += 1
    if total_pixels == 0:
        return 0.0
    return total_difference / (total_pixels * 255.0)


def compute_mouth_motion(
    previous_face: GrayImage,
    current_face: GrayImage,
    resize_width: int,
    resize_height: int,
) -> float:
    previous_resized = resize_gray_image(previous_face, resize_width, resize_height)
    current_resized = resize_gray_image(current_face, resize_width, resize_height)
    return mean_absolute_difference(
        previous_resized,
        current_resized,
        mouth_region(resize_width, resize_height),
    )


def compute_face_similarity(
    previous_face: GrayImage,
    current_face: GrayImage,
    resize_width: int,
    resize_height: int,
) -> float:
    previous_resized = resize_gray_image(previous_face, resize_width, resize_height)
    current_resized = resize_gray_image(current_face, resize_width, resize_height)
    difference = mean_absolute_difference(
        previous_resized,
        current_resized,
        full_frame_region(resize_width, resize_height),
    )
    return max(0.0, 1.0 - difference)
