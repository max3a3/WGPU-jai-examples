// Fish count, aquarium, repulsion, camera and lighting constants, mirroring `params.ts`.
#import "Basic";
#import "Math";

FISH_AMOUNT :: 1024 * 8;

FISH_MODEL_SCALE :: 0.07;

FISH_WALL_REPULSION_DISTANCE :: 0.1;

FISH_WALL_REPULSION_STRENGTH :: 0.0001;

FISH_MOUSE_RAY_REPULSION_DISTANCE :: 1.2;

FISH_MOUSE_RAY_REPULSION_STRENGTH :: 0.0015;

AQUARIUM_SIZE :: Vector3.{ 10.0, 4.0, 10.0 };

CAMERA_INITIAL_POSITION :: Vector4.{ -5.2, 0.0, -5.2, 1.0 };

CAMERA_INITIAL_TARGET :: Vector4.{ 0.0, 0.0, 0.0, 1.0 };

LIGHT_COLOR :: Vector3.{ 0.8, 0.8, 1.0 };

LIGHT_DIRECTION :: #run normalize(xyz(-1.0, 4.0, -1.0));

BACKGROUND_COLOR :: #run (1.0 / 255.0) * xyz(0.0, 122.0, 204.0);

FISH_FIELD_OF_VIEW :: PI / 4;

FISH_NEAR :: 0.1;

FISH_FAR :: 1000.0;
