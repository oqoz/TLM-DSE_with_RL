from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core_placement_reinforce.problem.problem_model import (
    Hardware,
    LayerGroup,
    LogicalEdge,
    LogicalNode,
    NodePartition,
    TensorLayoutTransform,
)
from core_placement_reinforce.problem.tlm_simulator.json_values import as_integer, as_json_array, as_json_object

if TYPE_CHECKING:
    from collections.abc import Mapping

WEIGHT_NODE_KIND = "weight"
COMPUTE_NODE_KIND = "compute"
OUTPUT_NODE_KIND = "output"
RESHAPE_TRANSFORM_KIND = "reshape"
ALIGNED_PARTITION_CONSTRAINT_PREFIX = "aligned:"
EINSUM_OUTPUT_SEPARATOR = "->"
EINSUM_OPERAND_SEPARATOR = ","


@dataclass(frozen=True)
class CaseTensor:
    name: str
    axes: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class CaseNodeInput:
    source_node_name: str
    transforms: tuple[TensorLayoutTransform, ...]


def read_case_hardware(case_data: Mapping[str, object]) -> Hardware:
    hardware_data = as_json_object(case_data["hardware"])
    cut = as_json_object(hardware_data["cut"])
    mapping = as_json_object(hardware_data["mapping"])
    return Hardware(
        grid_column_count=sum(as_integer(width) for width in as_json_array(cut["x"])),
        grid_row_count=sum(as_integer(height) for height in as_json_array(cut["y"])),
        core_router_ids=tuple(as_integer(router_id) for router_id in as_json_array(mapping["core"])),
        dram_router_ids=tuple(as_integer(router_id) for router_id in as_json_array(mapping["dram"])),
    )


def select_case_layer_group(case_data: Mapping[str, object], group_id: str | None) -> dict[str, object]:
    groups = [as_json_object(group) for group in as_json_array(case_data["layer_groups"])]
    group_ids = [str(group["id"]) for group in groups]
    if group_id is None and len(groups) == 1:
        return groups[0]
    if group_id in group_ids:
        return groups[group_ids.index(group_id)]
    message = f"set group to one of the case's layer groups {group_ids}, got {group_id!r}"
    raise ValueError(message)


def read_transform(transform_data: dict[str, object]) -> TensorLayoutTransform:
    return TensorLayoutTransform(
        kind=str(transform_data["op"]),
        target_shape=tuple(as_integer(size) for size in as_json_array(transform_data.get("target_shape", []))),
        permutation=tuple(as_integer(axis) for axis in as_json_array(transform_data.get("permutation", []))),
    )


def read_node_inputs(node_data: Mapping[str, object]) -> list[CaseNodeInput]:
    kind = node_data["kind"]
    if kind == OUTPUT_NODE_KIND:
        return [CaseNodeInput(source_node_name=str(node_data["from"]), transforms=())]
    if kind != COMPUTE_NODE_KIND:
        return []
    node_inputs: list[CaseNodeInput] = []
    for raw_input in as_json_array(node_data["inputs"]):
        if isinstance(raw_input, str):
            node_inputs.append(CaseNodeInput(source_node_name=raw_input, transforms=()))
            continue
        input_data = as_json_object(raw_input)
        node_inputs.append(
            CaseNodeInput(
                source_node_name=str(input_data["from"]),
                transforms=tuple(
                    read_transform(as_json_object(transform)) for transform in as_json_array(input_data["transforms"])
                ),
            )
        )
    return node_inputs


def permuted_shape(shape: tuple[int, ...], permutation: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(shape[axis] for axis in permutation)


def shape_after_transforms(shape: tuple[int, ...], transforms: tuple[TensorLayoutTransform, ...]) -> tuple[int, ...]:
    for transform in transforms:
        if transform.kind == RESHAPE_TRANSFORM_KIND:
            shape = transform.target_shape
        else:
            shape = permuted_shape(shape, transform.permutation)
    return shape


def resolve_case_tensor(
    node_name: str, node_data: Mapping[str, object], tensor_by_node_name: Mapping[str, CaseTensor]
) -> CaseTensor:
    kind = node_data["kind"]
    if kind == OUTPUT_NODE_KIND:
        return tensor_by_node_name[str(node_data["from"])]
    if kind != COMPUTE_NODE_KIND:
        return CaseTensor(
            name=node_name if kind == WEIGHT_NODE_KIND else f"{node_name}_output",
            axes=str(node_data["axes"]),
            shape=tuple(as_integer(size) for size in as_json_array(node_data["shape"])),
        )
    operand_axes, output_axes = str(node_data["einsum"]).split(EINSUM_OUTPUT_SEPARATOR)
    axis_lengths: dict[str, int] = {}
    for axes, node_input in zip(operand_axes.split(EINSUM_OPERAND_SEPARATOR), read_node_inputs(node_data), strict=True):
        source_shape = tensor_by_node_name[node_input.source_node_name].shape
        axis_lengths.update(zip(axes, shape_after_transforms(source_shape, node_input.transforms), strict=True))
    return CaseTensor(
        name=f"{node_name}_output",
        axes=output_axes,
        shape=tuple(axis_lengths[axis] for axis in output_axes),
    )


def resolve_case_tensors(node_data_by_name: Mapping[str, dict[str, object]]) -> dict[str, CaseTensor]:
    tensor_by_node_name: dict[str, CaseTensor] = {}
    pending_node_data_by_name = dict(node_data_by_name)
    while pending_node_data_by_name:
        ready_node_name = next(
            (
                node_name
                for node_name, node_data in pending_node_data_by_name.items()
                if all(node_input.source_node_name in tensor_by_node_name for node_input in read_node_inputs(node_data))
            ),
            None,
        )
        if ready_node_name is None:
            message = f"nodes {sorted(pending_node_data_by_name)} read unknown nodes or each other in a cycle"
            raise ValueError(message)
        tensor_by_node_name[ready_node_name] = resolve_case_tensor(
            ready_node_name, pending_node_data_by_name.pop(ready_node_name), tensor_by_node_name
        )
    return tensor_by_node_name


def read_node_partition(node_name: str, node_data: Mapping[str, object], tensor: CaseTensor) -> NodePartition:
    placement = as_json_object(node_data["placement"])
    split = as_json_object(placement.get("split", {}))
    router_ids = tuple(as_integer(router_id) for router_id in as_json_array(placement["routers"]))
    piece_count_per_output_axis = tuple(as_integer(split.get(axis, 1)) for axis in tensor.axes)
    if math.prod(piece_count_per_output_axis) != len(router_ids):
        message = (
            f"node {node_name!r} splits into {math.prod(piece_count_per_output_axis)} pieces "
            f"but lists {len(router_ids)} routers"
        )
        raise ValueError(message)
    return NodePartition(router_ids=router_ids, piece_count_per_output_axis=piece_count_per_output_axis)


def read_partition_constraints(node_data: Mapping[str, object]) -> dict[str, str]:
    alignment = as_json_object(as_json_object(node_data["placement"]).get("alignment", {}))
    return {axis: f"{ALIGNED_PARTITION_CONSTRAINT_PREFIX}{as_integer(size)}" for axis, size in alignment.items()}


def read_logical_node(
    node_name: str, node_data: Mapping[str, object], tensor: CaseTensor, edges: tuple[LogicalEdge, ...]
) -> LogicalNode:
    is_compute = node_data["kind"] == COMPUTE_NODE_KIND
    return LogicalNode(
        name=node_name,
        is_on_dram=not is_compute,
        reads_weights=node_data["kind"] == WEIGHT_NODE_KIND,
        einsum_equation=(
            str(node_data["einsum"]) if is_compute else f"{tensor.axes}{EINSUM_OUTPUT_SEPARATOR}{tensor.axes}"
        ),
        partition_constraint_by_einsum_letter=read_partition_constraints(node_data),
        input_edge_names=tuple(edge.name for edge in edges if edge.target_node_name == node_name),
        output_edge_names=tuple(edge.name for edge in edges if edge.source_node_name == node_name),
    )


def read_case_layer_group(group_data: Mapping[str, object]) -> LayerGroup:
    node_data_by_name = {
        str(node_name): as_json_object(node_data)
        for node_name, node_data in as_json_object(group_data["nodes"]).items()
    }
    tensor_by_node_name = resolve_case_tensors(node_data_by_name)
    edges = tuple(
        LogicalEdge(
            name=f"{node_name}:{position}",
            source_node_name=node_input.source_node_name,
            target_node_name=node_name,
            tensor_name=tensor_by_node_name[node_input.source_node_name].name,
            transforms=node_input.transforms,
        )
        for node_name, node_data in node_data_by_name.items()
        for position, node_input in enumerate(read_node_inputs(node_data))
    )
    return LayerGroup(
        group_key=str(group_data["id"]),
        node_by_name={
            node_name: read_logical_node(node_name, node_data, tensor_by_node_name[node_name], edges)
            for node_name, node_data in node_data_by_name.items()
        },
        edges=edges,
        tensor_shape_by_name={
            tensor_by_node_name[node_name].name: tensor_by_node_name[node_name].shape
            for node_name, node_data in node_data_by_name.items()
            if node_data["kind"] != OUTPUT_NODE_KIND
        },
        compute_partition_by_node_name={
            node_name: read_node_partition(node_name, node_data, tensor_by_node_name[node_name])
            for node_name, node_data in node_data_by_name.items()
            if node_data["kind"] == COMPUTE_NODE_KIND
        },
        tensor_partition_by_node_name={
            node_name: read_node_partition(node_name, node_data, tensor_by_node_name[node_name])
            for node_name, node_data in node_data_by_name.items()
            if node_data["kind"] != COMPUTE_NODE_KIND
        },
    )
