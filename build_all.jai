// Build every windowed example into .build. Run from the repository root with:
//   jaic build_all.jai
Basic :: #import "Basic";
Compiler :: #import "Compiler";
File :: #import "File";
File_Utilities :: #import "File_Utilities";
Process :: #import "Process";

EXAMPLES :: string.[
    "3d-fish",
    "blur-pass",
    "compute-pipeline",
    "confetti",
    "cubemap-reflection",
    "cubes",
    "fluid-atomics",
    "game-of-life",
    "metals",
    "ogpu-culling",
    "ogpu-instance",
    "ogpu-raycasting",
    "ogpu-scenegraph",
    "ogpu-skinning",
    "ogpu-transparency",
    "phong-reflection",
    "picking-cabinet",
    "point-light",
    "render-bundle",
    "stencil",
    "triangle",
];

#run build_all();

build_all :: () {
    Compiler.set_build_options_dc(.{do_output = false});

    if !File.make_directory_if_it_does_not_exist(".build") ||
       !File_Utilities.copy_directory("examples/assets", ".build/assets") {
        Compiler.compiler_report("Could not stage example assets in .build/assets");
        return;
    }

    for example: EXAMPLES {
        source := Basic.tprint("examples/%/main.jai", example);
        output := Basic.tprint(".build/%.exe", example);
        Basic.print("Building %...\n", example);

        result := Process.run_command("jaic", "-import_dir", "modules", source, "-exe", output);
        if result.type != .EXITED || result.exit_code != 0 {
            Compiler.compiler_report(Basic.tprint("Build failed for %", example));
            return;
        }
    }

    Basic.print("Built % examples in .build/\n", EXAMPLES.count);
}
