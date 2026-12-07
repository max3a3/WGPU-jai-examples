// Scene and mask fragment entries. Location 1 is the unsigned object ID target; the mask entry
// writes only the drawable colour target.

struct CabinetFragmentInput {
    @location(0) color: vec4f,
};

struct CabinetFragmentOutput {
    @location(0) color: vec4f,
    @location(1) id: u32,
};

@fragment
fn main(input: CabinetFragmentInput) -> CabinetFragmentOutput {
    var output: CabinetFragmentOutput;
    output.color = vec4f(input.color.rgb * obj.color.rgb, input.color.a * obj.color.a);
    output.id = obj.id;
    return output;
}

@fragment
fn mask() -> @location(0) vec4f {
    return vec4f(1.0);
}
