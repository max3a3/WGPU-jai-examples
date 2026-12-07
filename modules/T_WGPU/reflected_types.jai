// Device-independent metadata retained by a reflected render pipeline. The root owns one heap copy
// so ordinary pipeline/draw wrappers stay small while binding names and schemas remain immutable.

MAX_PIPELINE_BIND_GROUPS :: 8;
MAX_PIPELINE_GROUP_BINDINGS :: 8;

Reflected_Pipeline_Binding :: struct {
    name: string;
    binding: u32;
    visibility: WGPUShaderStage;
    min_size: u64;
    record: Uniform_Record;
}

Reflected_Pipeline_Group :: struct {
    index: u32;
    layout_record: s64;
    native_layout: WGPUBindGroupLayout;
    binding_count: s64;
    bindings: [MAX_PIPELINE_GROUP_BINDINGS] Reflected_Pipeline_Binding;
}

Reflected_Pipeline_Metadata :: struct {
    group_count: s64;
    groups: [MAX_PIPELINE_BIND_GROUPS] Reflected_Pipeline_Group;
}

#scope_module

free_reflected_pipeline_group :: (group: *Reflected_Pipeline_Group) {
    for index: 0..group.binding_count - 1 {
        binding := group.bindings[index];
        if binding.name.count free(binding.name);
        if binding.record.name.count free(binding.record.name);

        for field_index: 0..binding.record.field_count - 1 {
            if binding.record.fields[field_index].name.count free(binding.record.fields[field_index].name);
        }
    }

    group.binding_count = 0;
}

free_reflected_pipeline_metadata :: (metadata: *Reflected_Pipeline_Metadata) {
    for index: 0..metadata.group_count - 1 free_reflected_pipeline_group(*metadata.groups[index]);
    free(metadata);
}

reflected_pipeline_metadata_cleanup :: (record: *Resource_Record) {
    if record.payload free_reflected_pipeline_metadata(cast(*Reflected_Pipeline_Metadata) record.payload);
}
