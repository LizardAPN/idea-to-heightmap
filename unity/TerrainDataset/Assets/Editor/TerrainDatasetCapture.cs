// A self-contained Built-in render pipeline exporter. No game scenes are opened.
// All image buffers written below are explicitly top-to-bottom, RGB / float32 LE.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace HeightmapDataset
{
    public static class TerrainDatasetCapture
    {
        [Serializable] public sealed class CaptureJob
        {
            public int schema_version;
            public string output_dir;
            public CaptureSample[] samples;
            public bool trees;
            public int tree_count;
        }
        [Serializable] public sealed class CaptureSample
        {
            public string sample_id;
            public string height_file;
            public int height_size;
            public int terrain_resolution;
            public float extent_m;
            public int width;
            public int height;
            public float[] K;
            public float[] camera_to_world;
            public float near_m;
            public float far_m;
            public bool has_water;
            public float water_level_m;
            public string style;
            public int seed;
            public int geometry_seed;
        }
        [Serializable] public sealed class CaptureResult
        {
            public int schema_version = 1;
            public bool success;
            public string renderer = "unity-terrain-builtin-v1";
            public string unity_version;
            public string graphics_device;
            public int sample_count;
            public string error;
        }

        private const int GroundLayer = 8;
        private const int ObjectLayer = 9;
        private static readonly List<UnityEngine.Object> Owned = new List<UnityEngine.Object>();

        public static void Run()
        {
            string jobPath = Argument("-heightmapJob");
            string resultPath = Argument("-heightmapResult");
            var result = new CaptureResult {
                unity_version = Application.unityVersion,
                graphics_device = SystemInfo.graphicsDeviceName
            };
            try
            {
                if (GraphicsSettings.currentRenderPipeline != null)
                    throw new InvalidOperationException("This dedicated exporter requires the Built-in pipeline.");
                if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
                    throw new InvalidOperationException("Rendering requires a graphics device. Do not pass -nographics.");
                if (!SystemInfo.SupportsRenderTextureFormat(RenderTextureFormat.ARGBFloat))
                    throw new NotSupportedException("ARGBFloat render targets are required for metric depth.");
                var job = JsonUtility.FromJson<CaptureJob>(File.ReadAllText(jobPath));
                if (job == null || job.schema_version != 1 || job.samples == null || job.samples.Length == 0)
                    throw new InvalidDataException("Invalid or empty capture job.");
                Directory.CreateDirectory(job.output_dir);
                EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
                QualitySettings.antiAliasing = 0;
                QualitySettings.vSyncCount = 0;
                foreach (var sample in job.samples)
                {
                    try { Capture(sample, job); }
                    finally { Cleanup(); }
                    result.sample_count++;
                    Debug.Log("Captured " + sample.sample_id + " (" + result.sample_count + "/" + job.samples.Length + ")");
                }
                result.success = true;
            }
            catch (Exception error)
            {
                result.error = error.ToString();
                Debug.LogException(error);
            }
            finally
            {
                Cleanup();
                if (!String.IsNullOrEmpty(resultPath))
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(resultPath));
                    File.WriteAllText(resultPath, JsonUtility.ToJson(result, true));
                }
            }
            EditorApplication.Exit(result.success ? 0 : 1);
        }

        private static string Argument(string key)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < args.Length; i++) if (args[i] == key) return args[i + 1];
            throw new ArgumentException("Missing required argument " + key);
        }

        private static T Keep<T>(T value) where T : UnityEngine.Object { Owned.Add(value); return value; }
        private static void Cleanup()
        {
            for (int i = Owned.Count - 1; i >= 0; i--) if (Owned[i] != null) UnityEngine.Object.DestroyImmediate(Owned[i]);
            Owned.Clear();
            RenderTexture.active = null;
        }

        private static float[,] ReadHeight(CaptureSample sample)
        {
            byte[] bytes = File.ReadAllBytes(sample.height_file);
            int count = checked(sample.height_size * sample.height_size);
            if (bytes.Length != checked(count * 4)) throw new InvalidDataException("Height byte count mismatch.");
            var height = new float[sample.height_size, sample.height_size];
            using (var reader = new BinaryReader(new MemoryStream(bytes)))
                for (int row = 0; row < sample.height_size; row++)
                    for (int col = 0; col < sample.height_size; col++)
                    {
                        float v = reader.ReadSingle();
                        if (Single.IsNaN(v) || Single.IsInfinity(v)) throw new InvalidDataException("Nonfinite target height.");
                        height[row, col] = v;
                    }
            return height;
        }

        private static float Bilinear(float[,] a, float row, float col)
        {
            int n = a.GetLength(0);
            int r0 = Mathf.Clamp(Mathf.FloorToInt(row), 0, n - 1), c0 = Mathf.Clamp(Mathf.FloorToInt(col), 0, n - 1);
            int r1 = Mathf.Min(r0 + 1, n - 1), c1 = Mathf.Min(c0 + 1, n - 1);
            return Mathf.Lerp(Mathf.Lerp(a[r0, c0], a[r0, c1], col - c0),
                              Mathf.Lerp(a[r1, c0], a[r1, c1], col - c0), row - r0);
        }

        private static Material MaterialFor(Shader shader, CaptureSample sample, float min, float max, int kind)
        {
            var material = Keep(new Material(shader));
            material.SetFloat("_ClassId", kind);
            material.SetFloat("_Minimum", min);
            material.SetFloat("_Range", Mathf.Max(1, max - min));
            material.SetFloat("_Banding", sample.style == "toon" ? 1 : 0);
            var random = new System.Random(sample.seed);
            float angle = (float)random.NextDouble() * 2 * Mathf.PI;
            material.SetVector("_LightDirection", new Vector4(Mathf.Cos(angle), 0.9f, Mathf.Sin(angle), 0));
            if (sample.style == "clay")
            {
                var clay = new Color(0.68f, 0.53f, 0.40f);
                material.SetColor("_Grass", clay); material.SetColor("_Rock", clay); material.SetColor("_Snow", clay);
            }
            else if (sample.style == "toon")
            {
                material.SetColor("_Grass", new Color(0.34f, 0.63f, 0.24f));
                material.SetColor("_Rock", new Color(0.48f, 0.44f, 0.51f));
                material.SetColor("_Snow", new Color(0.96f, 0.96f, 0.91f));
            }
            material.SetColor("_Color", kind == 2 ? new Color(0.12f, 0.40f, 0.60f) : new Color(0.16f, 0.34f, 0.14f));
            return material;
        }

        private static void Capture(CaptureSample sample, CaptureJob job)
        {
            if (sample.K == null || sample.K.Length != 9 || sample.camera_to_world == null || sample.camera_to_world.Length != 16)
                throw new InvalidDataException("Camera arrays must be flattened 3x3 and 4x4 matrices.");
            Shader colourShader = Shader.Find("HeightmapDataset/Terrain");
            Shader depthShader = Shader.Find("Hidden/HeightmapDataset/Depth");
            if (colourShader == null || depthShader == null || !colourShader.isSupported || !depthShader.isSupported)
                throw new InvalidOperationException("Dataset shaders are missing, unsupported or failed to compile.");
            float[,] source = ReadHeight(sample);
            float min = Single.PositiveInfinity, max = Single.NegativeInfinity;
            foreach (float value in source) { min = Mathf.Min(min, value); max = Mathf.Max(max, value); }
            float span = Mathf.Max(1, max - min);
            int n = sample.terrain_resolution;
            if (n < 33 || n > 4097 || ((n - 1) & (n - 2)) != 0) throw new InvalidDataException("Invalid native Terrain resolution.");
            var heights = new float[n, n];
            for (int z = 0; z < n; z++)
                for (int x = 0; x < n; x++)
                    heights[z, x] = (Bilinear(source, (n - 1 - z) * (sample.height_size - 1f) / (n - 1),
                                                              x * (sample.height_size - 1f) / (n - 1)) - min) / span;
            var data = Keep(new TerrainData { heightmapResolution = n, size = new Vector3(sample.extent_m, span, sample.extent_m) });
            data.SetHeights(0, 0, heights);
            GameObject ground = Keep(Terrain.CreateTerrainGameObject(data));
            ground.name = "Dataset Terrain"; ground.layer = GroundLayer;
            ground.transform.position = new Vector3(-sample.extent_m / 2, min, -sample.extent_m / 2);
            var terrain = ground.GetComponent<Terrain>();
            terrain.drawInstanced = false; // The simple custom shader intentionally uses the non-instanced Terrain path.
            terrain.heightmapPixelError = 1;
            terrain.drawTreesAndFoliage = false;
            terrain.materialTemplate = MaterialFor(colourShader, sample, min, max, 1);
            terrain.Flush();

            // Re-export the ACTUAL Terrain surface at ML nodes after Unity's required 2^n+1 resampling.
            string prefix = Path.Combine(job.output_dir, sample.sample_id);
            using (var writer = new BinaryWriter(File.Create(prefix + ".target.f32")))
                for (int row = 0; row < sample.height_size; row++)
                    for (int col = 0; col < sample.height_size; col++)
                        writer.Write(min + data.GetInterpolatedHeight(col / (sample.height_size - 1f), 1 - row / (sample.height_size - 1f)));

            if (sample.has_water)
            {
                var water = Keep(GameObject.CreatePrimitive(PrimitiveType.Plane));
                water.name = "Opaque water surface"; water.layer = ObjectLayer;
                water.transform.position = new Vector3(0, sample.water_level_m, 0);
                water.transform.localScale = new Vector3(sample.extent_m / 10, 1, sample.extent_m / 10);
                water.GetComponent<Renderer>().sharedMaterial = MaterialFor(colourShader, sample, min, max, 2);
            }
            if (job.trees) AddTrees(sample, job.tree_count, data, min, colourShader, max);
            var cameraObject = Keep(new GameObject("Dataset Camera"));
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.enabled = false; camera.allowHDR = false; camera.allowMSAA = false;
            camera.renderingPath = RenderingPath.Forward;
            camera.nearClipPlane = sample.near_m; camera.farClipPlane = sample.far_m;
            float[] matrix = sample.camera_to_world;
            camera.transform.position = new Vector3(matrix[3], matrix[7], matrix[11]);
            camera.transform.rotation = Quaternion.LookRotation(new Vector3(matrix[2], matrix[6], matrix[10]),
                                                                 -new Vector3(matrix[1], matrix[5], matrix[9]));
            camera.aspect = sample.width / (float)sample.height;
            camera.fieldOfView = 2 * Mathf.Atan(sample.height / (2 * sample.K[4])) * Mathf.Rad2Deg;
            Matrix4x4 projection = camera.projectionMatrix;
            projection.m00 = 2 * sample.K[0] / sample.width;
            projection.m11 = 2 * sample.K[4] / sample.height;
            projection.m02 = 1 - 2 * (sample.K[2] + 0.5f) / sample.width;
            projection.m12 = 2 * (sample.K[5] + 0.5f) / sample.height - 1;
            camera.projectionMatrix = projection;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.64f, 0.78f, 0.88f, 1);
            camera.cullingMask = (1 << GroundLayer) | (1 << ObjectLayer);
            CaptureRgb(camera, sample, prefix + ".rgb.u8");
            camera.backgroundColor = new Color(0, 0, 0, 0);
            CaptureDepth(camera, depthShader, sample, prefix + ".scene.f32");
            camera.cullingMask = 1 << GroundLayer;
            CaptureDepth(camera, depthShader, sample, prefix + ".terrain.f32");
        }

        private static void AddTrees(CaptureSample sample, int count, TerrainData terrain, float baseHeight, Shader shader, float max)
        {
            var random = new System.Random(sample.geometry_seed ^ 8375);
            Material material = MaterialFor(shader, sample, baseHeight, max, 3);
            int placed = 0;
            for (int attempt = 0; attempt < count * 8 && placed < count; attempt++)
            {
                float u = (float)random.NextDouble(), v = (float)random.NextDouble();
                float h = baseHeight + terrain.GetInterpolatedHeight(u, v);
                if ((sample.has_water && h < sample.water_level_m + 1) || terrain.GetSteepness(u, v) > 35) continue;
                float size = sample.extent_m * (0.009f + 0.009f * (float)random.NextDouble());
                var crown = Keep(GameObject.CreatePrimitive(PrimitiveType.Sphere));
                crown.name = "Procedural tree crown"; crown.layer = ObjectLayer;
                crown.transform.position = new Vector3((u - 0.5f) * sample.extent_m, h + size * 0.85f, (v - 0.5f) * sample.extent_m);
                crown.transform.localScale = new Vector3(size * 0.65f, size * 1.5f, size * 0.65f);
                crown.GetComponent<Renderer>().sharedMaterial = material;
                placed++;
            }
        }

        private static void CaptureRgb(Camera camera, CaptureSample sample, string path)
        {
            var target = RenderTexture.GetTemporary(sample.width, sample.height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            var texture = new Texture2D(sample.width, sample.height, TextureFormat.RGBA32, false, true);
            try
            {
                camera.targetTexture = target; camera.Render(); RenderTexture.active = target;
                texture.ReadPixels(new Rect(0, 0, sample.width, sample.height), 0, 0, false); texture.Apply(false, false);
                Color32[] pixels = texture.GetPixels32();
                using (var writer = new BinaryWriter(File.Create(path)))
                    for (int row = sample.height - 1; row >= 0; row--)
                        for (int col = 0; col < sample.width; col++)
                        {
                            Color32 pixel = pixels[row * sample.width + col];
                            writer.Write(pixel.r); writer.Write(pixel.g); writer.Write(pixel.b);
                        }
            }
            finally { camera.targetTexture = null; RenderTexture.active = null; RenderTexture.ReleaseTemporary(target); UnityEngine.Object.DestroyImmediate(texture); }
        }

        private static void CaptureDepth(Camera camera, Shader shader, CaptureSample sample, string path)
        {
            var target = RenderTexture.GetTemporary(sample.width, sample.height, 24, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
            var texture = new Texture2D(sample.width, sample.height, TextureFormat.RGBAFloat, false, true);
            try
            {
                camera.targetTexture = target; camera.RenderWithShader(shader, ""); RenderTexture.active = target;
                texture.ReadPixels(new Rect(0, 0, sample.width, sample.height), 0, 0, false); texture.Apply(false, false);
                Color[] pixels = texture.GetPixels();
                using (var writer = new BinaryWriter(File.Create(path)))
                    for (int row = sample.height - 1; row >= 0; row--)
                        for (int col = 0; col < sample.width; col++)
                        {
                            Color p = pixels[row * sample.width + col];
                            writer.Write(p.r); writer.Write(p.g); // optical-z metres and semantic class
                        }
            }
            finally { camera.targetTexture = null; RenderTexture.active = null; RenderTexture.ReleaseTemporary(target); UnityEngine.Object.DestroyImmediate(texture); }
        }
    }
}
