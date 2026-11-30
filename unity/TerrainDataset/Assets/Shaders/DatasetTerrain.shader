Shader "HeightmapDataset/Terrain"
{
    Properties
    {
        _Grass ("Grass", Color) = (0.29,0.45,0.21,1)
        _Rock ("Rock", Color) = (0.39,0.37,0.34,1)
        _Snow ("Snow", Color) = (0.90,0.93,0.94,1)
        _Color ("Object colour", Color) = (0.2,0.4,0.2,1)
        _Minimum ("Minimum height", Float) = 0
        _Range ("Height range", Float) = 100
        _Banding ("Toon banding", Float) = 0
        _ClassId ("Semantic class", Float) = 1
        _LightDirection ("Light direction", Vector) = (0.5,0.8,-0.3,0)
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" "TerrainCompatible"="True" }
        Pass
        {
            ZWrite On
            Cull Back
            CGPROGRAM
            #pragma target 3.0
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            struct appdata { float4 vertex : POSITION; float3 normal : NORMAL; };
            struct v2f { float4 pos : SV_POSITION; float3 world : TEXCOORD0; float3 normal : TEXCOORD1; };
            float4 _Grass, _Rock, _Snow, _Color, _LightDirection;
            float _Minimum, _Range, _Banding, _ClassId;
            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.world = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.normal = UnityObjectToWorldNormal(v.normal);
                return o;
            }
            fixed4 frag(v2f i) : SV_Target
            {
                float3 n = normalize(i.normal);
                float shade = saturate(dot(n, normalize(_LightDirection.xyz)));
                if (_Banding > 0.5) shade = floor(shade * 3.0 + 0.5) / 3.0;
                float elevation = saturate((i.world.y - _Minimum) / max(_Range, 0.01));
                float slope = 1.0 - saturate(n.y);
                float3 terrain = lerp(_Grass.rgb, _Rock.rgb, smoothstep(0.12, 0.52, slope));
                terrain = lerp(terrain, _Snow.rgb, smoothstep(0.76, 0.97, elevation));
                float3 colour = (_ClassId < 1.5) ? terrain : _Color.rgb;
                return fixed4(colour * (0.42 + 0.58 * shade), 1.0);
            }
            ENDCG
        }
    }
    Fallback Off
}
