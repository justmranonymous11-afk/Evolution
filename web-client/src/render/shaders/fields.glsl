// Streamed per-cell fields, smoothly interpolated on the sphere.
uniform samplerCube uField0; // temperature / 300 K, ice m, living carbon / 1000, cloud optical depth
uniform samplerCube uField1; // continental fraction, crust age / 100 Myr, orogeny / 10 m, vent fraction
uniform samplerCube uField2; // wind vector m/s, wave height m
uniform samplerCube uField3; // snow fraction, sea-ice fraction, precipitation (log), lava flux
uniform samplerCube uField4; // lava temperature / 1000 K, river, ash m, elevation m (mean of the cells around)
uniform samplerCube uField5; // living carbon / 1000 times its pigment reflectance rgb, living carbon / 1000
uniform samplerCube uField6; // cloud pattern (clouds.ts): centre, spread, log gain; log optical depth
