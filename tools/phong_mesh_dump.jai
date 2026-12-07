// Dumps the Jai parser's expanded teapot stream for tools/compare_phong_mesh.mjs.
// Build with: jaic -import_dir modules tools/phong_mesh_dump.jai -exe .build/phong_mesh_dump.exe
#import "File";
#load "../examples/phong-reflection/model.jai";

main :: () {
    args := get_command_line_arguments();

    if args.count != 3 {
        print("usage: phong_mesh_dump OUTPUT.teapot.bin INPUT.obj\n");
        exit(2);
    }

    mesh, loaded := load_phong_object(args[2]);

    if !loaded exit(1);

    defer array_free(mesh.vertices);

    if !write_entire_file(args[1], mesh.vertices.data,
                          mesh.vertices.count * size_of(Phong_Vertex)) exit(1);
}
