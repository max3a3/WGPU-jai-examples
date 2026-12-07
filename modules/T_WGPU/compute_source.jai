// Compile-time specialization of a guarded compute source against a resource struct.
//
// The scanner finds the free value names in a WGSL module; matching them against direct stored
// members of the resource type gives the capture list in declaration order. The generated guarded
// entry and its invocation-count uniform receive names that do not occur in the source.
// The resource names a compute source references, in the resource type's declaration order.
// Returns an empty array and `false`, after logging why, when the source or a matched resource is
// unsupported. The caller frees the result.
computeCaptureNames :: ($SOURCE: string, $ENTRY: string, $T: Type) -> names: [..] string, success: bool {
    specialization, specialized := guarded_compute_specialization(SOURCE, ENTRY, T);

    if specialization.entry_name.count free(specialization.entry_name);
    if specialization.count_name.count free(specialization.count_name);
    if specialization.error.count free(specialization.error);

    names = specialization.names;
    if !specialized {
        array_reset(*names);
        return names, false;
    }
    return names, true;
}

#scope_module

// The names and generated identifiers for one compute source/resource combination.
Compute_Specialization :: struct {
    names: [..] string;
    entry_name: string;
    count_name: string;
    error: string;
}

// Scans `source` and matches its free names against the stored members of `T`. `entry_name` and
// `count_name` are collision-free identifiers for the generated wrapping entry point and its
// bounded-invocation uniform. The matcher is shared with stage resource records.
guarded_compute_specialization :: (source: string, entry: string, $T: Type) -> result: Compute_Specialization, success: bool {
    if type_info(T).type != .STRUCT {
        result.error = sprint("TypeGPU: the compute resources for '%' must be a struct", entry);
        return result, false;
    }

    struct_info := cast(*Type_Info_Struct) type_info(T);

    matches, identifiers, matched := scan_resource_captures(source, entry, struct_info, null, .Compute, *result.error);

    defer {
        array_free(matches);
        array_free(identifiers);
    }

    if !matched return result, false;

    for match: matches array_add(*result.names, match.name);

    taken: [..] string;
    defer array_free(taken);

    for name: identifiers array_add(*taken, name);
    for name: result.names array_add(*taken, name);

    result.entry_name = unique_wgsl_name(taken, "tgpu_guarded_entry");
    result.count_name = unique_wgsl_name(taken, "tgpu_invocation_count");

    return result, true;
}
// Picks `base`, or `base_N` for the first N not present in `taken`. The caller frees the result.
unique_wgsl_name :: (taken: [] string, base: string) -> string {
    candidate := copy_string(base);
    suffix: s64;

    while wgsl_name_in(taken, candidate) {
        free(candidate);

        suffix += 1;

        builder: String_Builder;
        print_to_builder(*builder, "%_%", base, suffix);
        candidate = builder_to_string(*builder);
        free_buffers(*builder);
    }

    return candidate;
}

