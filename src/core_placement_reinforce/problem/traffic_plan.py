from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from itertools import starmap
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from core_placement_reinforce.problem.problem_model import (
        LayerGroup,
        LogicalEdge,
        NodePartition,
        TensorLayoutTransform,
    )

logger = logging.getLogger(__name__)

EINSUM_EQUATION_PATTERN = re.compile(r"^([a-z]+)(?:,([a-z]+))?->([a-z]+)$")
UNDRIVEN_AXIS = -1
UNPLACED_ROUTER_ID = -1


@dataclass(frozen=True)
class TrafficFlow:
    source_router_id: int
    tensor_name: str
    recipient_router_ids: tuple[int, ...]
    element_count: int
    lower_bounds: tuple[int, ...]
    upper_bounds: tuple[int, ...]


@dataclass(frozen=True)
class CoreComputeOperation:
    core_router_id: int
    multiply_accumulate_count: int
    node_name: str


@dataclass(frozen=True)
class TrafficPlan:
    flows: tuple[TrafficFlow, ...]
    compute_operations: tuple[CoreComputeOperation, ...]


@dataclass
class TensorBox:
    lower_bounds: list[int]
    upper_bounds: list[int]
    router_id: int = UNPLACED_ROUTER_ID


@dataclass
class CoreOperandChunks:
    input_letters: str
    weight_letters: str
    output_letters: str
    input_chunk_shapes: list[list[int]] = field(default_factory=list)
    weight_chunk_shapes: list[list[int]] = field(default_factory=list)


@dataclass(frozen=True)
class PartitionCut:
    tensor_name: str
    partition: NodePartition
    tensor_shape: list[int]
    constraint_by_einsum_letter: Mapping[str, str]
    driver_axis_by_tensor_axis: dict[int, int]
    einsum_letter_by_driver_axis: dict[int, str]


@dataclass(frozen=True)
class EinsumOperandLetters:
    input_letters: str
    weight_letters: str
    output_letters: str


BoxesByRouterByTensor: TypeAlias = dict[str, dict[int, list[TensorBox]]]


def partition_range(total_size: int, piece_count: int, piece_index: int, alignment: int = 1) -> tuple[int, int]:
    if piece_count <= 1:
        return 0, total_size
    alignment = max(alignment, 1)
    base_size = (total_size // piece_count // alignment) * alignment
    bonus_piece_count = (total_size - base_size * piece_count) // alignment
    if piece_index < bonus_piece_count:
        start = piece_index * (base_size + alignment)
        end = start + base_size + alignment
    else:
        start = bonus_piece_count * (base_size + alignment) + (piece_index - bonus_piece_count) * base_size
        end = start + base_size
    return start, total_size if piece_index == piece_count - 1 else end


def plan_traffic(group: LayerGroup) -> TrafficPlan:
    source_boxes: BoxesByRouterByTensor = {}
    target_boxes: BoxesByRouterByTensor = {}
    node_name_by_router_id: dict[int, str] = {}
    chunks_by_router_id: dict[int, CoreOperandChunks] = {}
    for node_name, partition in group.compute_partition_by_node_name.items():
        for router_id in partition.router_ids:
            node_name_by_router_id[int(router_id)] = node_name

    seen_tensor_names: set[str] = set()
    for edge in group.edges:
        if edge.tensor_name not in seen_tensor_names:
            cut_source_boxes(group, edge, source_boxes)
            seen_tensor_names.add(edge.tensor_name)
        cut_target_boxes_and_record_core_chunks(group, edge, target_boxes, chunks_by_router_id)

    flows = build_cell_flows(source_boxes, target_boxes)
    log_tensors_with_mismatched_volume(source_boxes, target_boxes, flows)
    return TrafficPlan(
        flows=flows,
        compute_operations=count_core_compute_operations(chunks_by_router_id, node_name_by_router_id),
    )


def node_partition(group: LayerGroup, node_name: str) -> NodePartition:
    if group.node_by_name[node_name].is_on_dram:
        return group.tensor_partition_by_node_name[node_name]
    return group.compute_partition_by_node_name[node_name]


def read_einsum_operand_letters(einsum_equation: str) -> EinsumOperandLetters:
    match = EINSUM_EQUATION_PATTERN.match(einsum_equation)
    if match is None:
        return EinsumOperandLetters(input_letters="", weight_letters="", output_letters="")
    return EinsumOperandLetters(
        input_letters=match.group(1),
        weight_letters=match.group(2) or "",
        output_letters=match.group(3) or "",
    )


def cut_source_boxes(group: LayerGroup, edge: LogicalEdge, source_boxes: BoxesByRouterByTensor) -> None:
    node = group.node_by_name[edge.source_node_name]
    partition = node_partition(group, edge.source_node_name)
    tensor_shape = list(group.tensor_shape_by_name[edge.tensor_name])
    output_letters = read_einsum_operand_letters(node.einsum_equation).output_letters
    axes = range(len(partition.piece_count_per_output_axis)) if node.is_on_dram else range(len(tensor_shape))
    add_partition_boxes(
        source_boxes,
        PartitionCut(
            tensor_name=edge.tensor_name,
            partition=partition,
            tensor_shape=tensor_shape,
            constraint_by_einsum_letter=node.partition_constraint_by_einsum_letter,
            driver_axis_by_tensor_axis={axis: axis for axis in axes},
            einsum_letter_by_driver_axis={axis: output_letters[axis] for axis in axes if axis < len(output_letters)},
        ),
    )


def target_axis_drivers(
    tensor_axis_count: int,
    required_letters: str,
    output_letters: str,
    output_axis_count: int,
) -> tuple[dict[int, int], dict[int, str]]:
    driver_axis_by_tensor_axis: dict[int, int] = {}
    einsum_letter_by_driver_axis: dict[int, str] = {}
    for tensor_axis in range(tensor_axis_count):
        if tensor_axis < len(required_letters):
            letter = required_letters[tensor_axis]
            driver_axis = output_letters.find(letter)
            if driver_axis != UNDRIVEN_AXIS and driver_axis < output_axis_count:
                driver_axis_by_tensor_axis[tensor_axis] = driver_axis
                einsum_letter_by_driver_axis[driver_axis] = letter
            else:
                driver_axis_by_tensor_axis[tensor_axis] = UNDRIVEN_AXIS
    return driver_axis_by_tensor_axis, einsum_letter_by_driver_axis


def cut_target_boxes_and_record_core_chunks(
    group: LayerGroup,
    edge: LogicalEdge,
    target_boxes: BoxesByRouterByTensor,
    chunks_by_router_id: dict[int, CoreOperandChunks],
) -> None:
    node = group.node_by_name[edge.target_node_name]
    shapes_before_and_after_each_transform, final_shape = trace_shapes_through_transforms(
        edge, list(group.tensor_shape_by_name[edge.tensor_name])
    )
    letters = read_einsum_operand_letters(node.einsum_equation)
    edge_carries_input_operand = node.input_edge_names[0] == edge.name
    partition = node_partition(group, edge.target_node_name)
    undoable_transforms = [transform for transform in edge.transforms if transform.kind in {"reshape", "transpose"}]
    driver_axis_by_tensor_axis, einsum_letter_by_driver_axis = target_axis_drivers(
        len(final_shape),
        letters.input_letters if edge_carries_input_operand else letters.weight_letters,
        letters.output_letters,
        len(partition.piece_count_per_output_axis),
    )
    add_partition_boxes(
        target_boxes,
        PartitionCut(
            tensor_name=edge.tensor_name,
            partition=partition,
            tensor_shape=final_shape,
            constraint_by_einsum_letter=node.partition_constraint_by_einsum_letter,
            driver_axis_by_tensor_axis=driver_axis_by_tensor_axis,
            einsum_letter_by_driver_axis=einsum_letter_by_driver_axis,
        ),
    )
    if edge.tensor_name not in target_boxes:
        return
    for router_id in partition.router_ids:
        boxes = target_boxes[edge.tensor_name].get(router_id)
        if boxes is None or len(boxes) == 0:
            continue
        box = boxes[-1]
        if not node.is_on_dram:
            core_chunks = chunks_by_router_id.setdefault(
                router_id,
                CoreOperandChunks(letters.input_letters, letters.weight_letters, letters.output_letters),
            )
            chunk_shape = [upper - lower for lower, upper in zip(box.lower_bounds, box.upper_bounds, strict=True)]
            if edge_carries_input_operand:
                core_chunks.input_chunk_shapes.append(chunk_shape)
            else:
                core_chunks.weight_chunk_shapes.append(chunk_shape)
        if undoable_transforms:
            carry_box_back_to_producer_layout(box, undoable_transforms, shapes_before_and_after_each_transform)


def trace_shapes_through_transforms(edge: LogicalEdge, tensor_shape: list[int]) -> tuple[list[list[int]], list[int]]:
    shapes: list[list[int]] = [list(tensor_shape)]
    current_shape: list[int] = list(tensor_shape)
    for transform in edge.transforms:
        if transform.kind == "reshape":
            target_shape: list[int] = list(transform.target_shape)
            if -1 in target_shape:
                known_size = math.prod(size for size in target_shape if size != -1)
                if known_size > 0:
                    target_shape[target_shape.index(-1)] = math.prod(current_shape) // known_size
            current_shape = target_shape
        elif transform.kind == "transpose":
            current_shape = [current_shape[axis] for axis in transform.permutation]
        shapes.append(list(current_shape))
    return shapes, shapes[-1]


def add_partition_boxes(boxes: BoxesByRouterByTensor, cut: PartitionCut) -> None:
    piece_count_per_axis = list(cut.partition.piece_count_per_output_axis)
    if not piece_count_per_axis:
        return
    piece_index_per_axis = [0] * len(piece_count_per_axis)
    for router_id in cut.partition.router_ids:
        if router_id != UNPLACED_ROUTER_ID:
            lower_bounds = [0] * len(cut.tensor_shape)
            upper_bounds = [0] * len(cut.tensor_shape)
            for tensor_axis, axis_size in enumerate(cut.tensor_shape):
                driver_axis = cut.driver_axis_by_tensor_axis.get(tensor_axis, UNDRIVEN_AXIS)
                if driver_axis != UNDRIVEN_AXIS and driver_axis < len(piece_count_per_axis):
                    lower_bounds[tensor_axis], upper_bounds[tensor_axis] = partition_range(
                        axis_size,
                        piece_count_per_axis[driver_axis],
                        piece_index_per_axis[driver_axis],
                        read_alignment(
                            cut.constraint_by_einsum_letter.get(
                                cut.einsum_letter_by_driver_axis.get(driver_axis, ""), ""
                            )
                        ),
                    )
                else:
                    upper_bounds[tensor_axis] = axis_size
            boxes.setdefault(cut.tensor_name, {}).setdefault(router_id, []).append(
                TensorBox(lower_bounds, upper_bounds, router_id)
            )
        advance_piece_index_with_last_axis_fastest(piece_index_per_axis, piece_count_per_axis)


def advance_piece_index_with_last_axis_fastest(
    piece_index_per_axis: list[int], piece_count_per_axis: list[int]
) -> None:
    for axis in range(len(piece_count_per_axis) - 1, -1, -1):
        piece_index_per_axis[axis] += 1
        if piece_index_per_axis[axis] < piece_count_per_axis[axis]:
            return
        piece_index_per_axis[axis] = 0


def read_alignment(constraint: str) -> int:
    if "aligned" not in constraint:
        return 1
    try:
        return int(constraint.split(":")[1])
    except (IndexError, ValueError):
        return 1


class ReshapeRangeUndoer:
    def __init__(self, box: TensorBox, shape_before: list[int], shape_after: list[int]) -> None:
        self.box = box
        self.shape_before = shape_before
        self.shape_after = shape_after
        self.lower_bounds = [0] * len(shape_before)
        self.upper_bounds = [0] * len(shape_before)

    def undo(self) -> None:
        before_axis = 0
        after_axis = 0
        while before_axis < len(self.shape_before) and after_axis < len(self.shape_after):
            if self.shape_before[before_axis] == self.shape_after[after_axis]:
                self.lower_bounds[before_axis] = self.box.lower_bounds[after_axis]
                self.upper_bounds[before_axis] = self.box.upper_bounds[after_axis]
                before_axis += 1
                after_axis += 1
            elif self.shape_before[before_axis] < self.shape_after[after_axis]:
                before_axis = self.unflatten_range_of_merged_axes(before_axis, after_axis)
                after_axis += 1
            else:
                after_axis = self.flatten_range_of_split_axis(before_axis, after_axis)
                before_axis += 1
        self.box.lower_bounds = self.lower_bounds
        self.box.upper_bounds = self.upper_bounds

    def unflatten_range_of_merged_axes(self, first_before_axis: int, after_axis: int) -> int:
        merged_size = 1
        end_before_axis = first_before_axis
        while merged_size < self.shape_after[after_axis] and end_before_axis < len(self.shape_before):
            merged_size *= self.shape_before[end_before_axis]
            end_before_axis += 1
        stride = merged_size
        remaining_low = self.box.lower_bounds[after_axis]
        remaining_high = self.box.upper_bounds[after_axis] - 1
        for before_axis in range(first_before_axis, end_before_axis):
            stride //= self.shape_before[before_axis]
            self.lower_bounds[before_axis], remaining_low = remaining_low // stride, remaining_low % stride
            self.upper_bounds[before_axis], remaining_high = remaining_high // stride + 1, remaining_high % stride
            if (
                before_axis > first_before_axis
                and self.upper_bounds[before_axis - 1] - self.lower_bounds[before_axis - 1] > 1
            ):
                self.lower_bounds[before_axis] = 0
                self.upper_bounds[before_axis] = self.shape_before[before_axis]
        return end_before_axis

    def flatten_range_of_split_axis(self, before_axis: int, first_after_axis: int) -> int:
        merged_size = 1
        end_after_axis = first_after_axis
        while merged_size < self.shape_before[before_axis] and end_after_axis < len(self.shape_after):
            merged_size *= self.shape_after[end_after_axis]
            end_after_axis += 1
        stride = merged_size
        flat_low = 0
        flat_high = 0
        for after_axis in range(first_after_axis, end_after_axis):
            stride //= self.shape_after[after_axis]
            flat_low += self.box.lower_bounds[after_axis] * stride
            flat_high += (self.box.upper_bounds[after_axis] - 1) * stride
        self.lower_bounds[before_axis] = flat_low
        self.upper_bounds[before_axis] = flat_high + 1
        return end_after_axis


def undo_transpose(box: TensorBox, transform: TensorLayoutTransform, rank_before: int) -> None:
    lower_bounds = [0] * rank_before
    upper_bounds = [0] * rank_before
    for axis, source_axis in enumerate(transform.permutation):
        lower_bounds[source_axis] = box.lower_bounds[axis]
        upper_bounds[source_axis] = box.upper_bounds[axis]
    box.lower_bounds = lower_bounds
    box.upper_bounds = upper_bounds


def carry_box_back_to_producer_layout(
    box: TensorBox,
    transforms: Sequence[TensorLayoutTransform],
    shapes_before_and_after_each_transform: list[list[int]],
) -> None:
    shape_index = len(shapes_before_and_after_each_transform) - 1
    for transform in reversed(transforms):
        shape_after = shapes_before_and_after_each_transform[shape_index]
        shape_before = shapes_before_and_after_each_transform[shape_index - 1]
        shape_index -= 1
        if transform.kind == "reshape":
            ReshapeRangeUndoer(box, shape_before, shape_after).undo()
        else:
            undo_transpose(box, transform, len(shape_before))


def build_cell_flows(
    source_boxes: BoxesByRouterByTensor, target_boxes: BoxesByRouterByTensor
) -> tuple[TrafficFlow, ...]:
    flows: list[TrafficFlow] = []
    for tensor_name in sorted(source_boxes):
        if "weight" in tensor_name:
            continue
        needed_boxes = [box for boxes in target_boxes.get(tensor_name, {}).values() for box in boxes]
        for router_id in sorted(source_boxes[tensor_name]):
            for source_box in source_boxes[tensor_name][router_id]:
                flows.extend(split_source_box_into_cell_flows(source_box, tensor_name, needed_boxes))
    return tuple(flows)


def overlapping_boxes(source_box: TensorBox, needed_boxes: list[TensorBox]) -> list[TensorBox]:
    overlaps: list[TensorBox] = []
    for needed_box in needed_boxes:
        lower_bounds = list(starmap(max, zip(needed_box.lower_bounds, source_box.lower_bounds, strict=False)))
        upper_bounds = list(starmap(min, zip(needed_box.upper_bounds, source_box.upper_bounds, strict=False)))
        if all(upper > lower for lower, upper in zip(lower_bounds, upper_bounds, strict=True)):
            overlaps.append(TensorBox(lower_bounds, upper_bounds, needed_box.router_id))
    return overlaps


class CellFlowCollector:
    def __init__(self, source_box: TensorBox, tensor_name: str, overlaps: list[TensorBox]) -> None:
        self.source_box = source_box
        self.tensor_name = tensor_name
        self.overlaps = overlaps
        self.rank = len(source_box.lower_bounds)
        self.cut_points_per_axis = [
            sorted(
                {source_box.lower_bounds[axis], source_box.upper_bounds[axis]}
                | {box.lower_bounds[axis] for box in overlaps}
                | {box.upper_bounds[axis] for box in overlaps}
            )
            for axis in range(self.rank)
        ]
        self.cell_lower_bounds = [0] * self.rank
        self.cell_upper_bounds = [0] * self.rank
        self.flows: list[TrafficFlow] = []

    def collect_from_axis(self, axis: int) -> None:
        if axis == self.rank:
            self.record_current_cell()
            return
        cut_points = self.cut_points_per_axis[axis]
        for cut_index in range(len(cut_points) - 1):
            self.cell_lower_bounds[axis] = cut_points[cut_index]
            self.cell_upper_bounds[axis] = cut_points[cut_index + 1]
            if self.cell_upper_bounds[axis] > self.cell_lower_bounds[axis]:
                self.collect_from_axis(axis + 1)

    def record_current_cell(self) -> None:
        recipient_router_ids = tuple(
            box.router_id
            for box in self.overlaps
            if all(
                box.lower_bounds[axis] <= self.cell_lower_bounds[axis]
                and box.upper_bounds[axis] >= self.cell_upper_bounds[axis]
                for axis in range(self.rank)
            )
        )
        if recipient_router_ids:
            element_count = math.prod(
                self.cell_upper_bounds[axis] - self.cell_lower_bounds[axis] for axis in range(self.rank)
            )
            self.flows.append(
                TrafficFlow(
                    self.source_box.router_id,
                    self.tensor_name,
                    recipient_router_ids,
                    element_count,
                    tuple(self.cell_lower_bounds),
                    tuple(self.cell_upper_bounds),
                )
            )


def split_source_box_into_cell_flows(
    source_box: TensorBox, tensor_name: str, needed_boxes: list[TensorBox]
) -> list[TrafficFlow]:
    if len(source_box.lower_bounds) != len(source_box.upper_bounds) or any(
        upper <= lower for lower, upper in zip(source_box.lower_bounds, source_box.upper_bounds, strict=False)
    ):
        return []
    overlaps = overlapping_boxes(source_box, needed_boxes)
    if not overlaps:
        return []
    collector = CellFlowCollector(source_box, tensor_name, overlaps)
    collector.collect_from_axis(0)
    return collector.flows


def log_tensors_with_mismatched_volume(
    source_boxes: BoxesByRouterByTensor,
    target_boxes: BoxesByRouterByTensor,
    flows: tuple[TrafficFlow, ...],
) -> None:
    for tensor_name in sorted(target_boxes):
        if "weight" in tensor_name:
            continue
        needed_boxes = [box for boxes in target_boxes[tensor_name].values() for box in boxes]
        expected_volume = sum(
            cell.element_count * len(cell.recipient_router_ids)
            for boxes in source_boxes.get(tensor_name, {}).values()
            for box in boxes
            for cell in split_source_box_into_cell_flows(box, tensor_name, needed_boxes)
        )
        delivered_volume = sum(
            flow.element_count * len(flow.recipient_router_ids) for flow in flows if flow.tensor_name == tensor_name
        )
        if expected_volume != delivered_volume:
            logger.error(
                "traffic for tensor %r delivers %d bytes, its placed sources can send %d",
                tensor_name,
                delivered_volume,
                expected_volume,
            )


def chunk_at_or_first(chunk_shapes: list[list[int]], chunk_index: int) -> list[int]:
    if chunk_index < len(chunk_shapes):
        return chunk_shapes[chunk_index]
    return chunk_shapes[0] if chunk_shapes else []


def multiply_accumulate_count_of_chunk(core_chunks: CoreOperandChunks, chunk_index: int) -> int:
    input_shape = chunk_at_or_first(core_chunks.input_chunk_shapes, chunk_index)
    weight_shape = chunk_at_or_first(core_chunks.weight_chunk_shapes, chunk_index)
    reduced_axis_size = 1
    input_size_by_letter: dict[str, int] = {}
    if input_shape:
        for axis, letter in enumerate(core_chunks.input_letters):
            if core_chunks.output_letters.find(letter) == UNDRIVEN_AXIS:
                reduced_axis_size = input_shape[axis]
            input_size_by_letter[letter] = input_shape[axis]
    weight_size_by_letter: dict[str, int] = {}
    if weight_shape:
        for axis, letter in enumerate(core_chunks.weight_letters):
            weight_size_by_letter[letter] = weight_shape[axis]
    output_element_count = 1
    for letter in core_chunks.output_letters:
        if letter in input_size_by_letter:
            output_element_count *= input_size_by_letter[letter]
        elif letter in weight_size_by_letter:
            output_element_count *= weight_size_by_letter[letter]
    return output_element_count * reduced_axis_size


def count_core_compute_operations(
    chunks_by_router_id: dict[int, CoreOperandChunks], node_name_by_router_id: dict[int, str]
) -> tuple[CoreComputeOperation, ...]:
    operations: list[CoreComputeOperation] = []
    for router_id in sorted(chunks_by_router_id):
        core_chunks = chunks_by_router_id[router_id]
        if not core_chunks.input_chunk_shapes and not core_chunks.weight_chunk_shapes:
            logger.warning("Core %s has no input/weight data", router_id)
            continue
        chunk_count = max(len(core_chunks.input_chunk_shapes), len(core_chunks.weight_chunk_shapes))
        total_count = sum(
            multiply_accumulate_count_of_chunk(core_chunks, chunk_index) for chunk_index in range(chunk_count)
        )
        operations.append(
            CoreComputeOperation(
                core_router_id=router_id,
                multiply_accumulate_count=total_count,
                node_name=node_name_by_router_id.get(router_id, ""),
            )
        )
    return tuple(operations)
