using System.Text;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace IndustrialVision.Onnx.Tests.TestSupport;

/// <summary>
/// 最小 .npy 读取器：只支持阶段一 03 脚本的产出格式（np.save 默认产物：
/// v1/v2 头、"&lt;f4" 小端 float32、C 顺序、非 fortran）。
/// 自写约 70 行解析器换来测试侧零第三方依赖——npy 格式本身极简
/// （6 字节 magic + 2 字节版本 + 头长度 + JSON 式头字典 + 原始数据），
/// 实现它本身就是对 B 段张量内存布局的一次验证。
/// </summary>
public static class NpyReader
{
    public static DenseTensor<float> Load(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);

        // \x93NUMPY 魔数
        ReadOnlySpan<byte> magic = [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];
        if (!bytes.AsSpan(0, 6).SequenceEqual(magic))
            throw new InvalidDataException($"{path}: not a npy file");

        byte major = bytes[6];
        int headerLen, headerStart;
        if (major == 1)
        {
            headerLen = BitConverter.ToUInt16(bytes, 8);
            headerStart = 10;
        }
        else if (major is 2 or 3)
        {
            headerLen = (int)BitConverter.ToUInt32(bytes, 8);
            headerStart = 12;
        }
        else
        {
            throw new InvalidDataException($"{path}: unsupported npy version {major}");
        }

        string header = Encoding.UTF8.GetString(bytes, headerStart, headerLen);
        if (!header.Contains("'descr': '<f4'"))
            throw new InvalidDataException($"{path}: only '<f4' float32 supported, got: {ExtractDescr(header)}");
        if (header.Contains("'fortran_order': True"))
            throw new InvalidDataException($"{path}: fortran order not supported");

        int[] dims = ParseShape(header);
        long count = 1;
        foreach (int d in dims) count *= d;

        int dataStart = headerStart + headerLen;
        var data = new float[count];
        System.Buffer.BlockCopy(bytes, dataStart, data, 0, checked((int)(count * sizeof(float))));

        return new DenseTensor<float>(data.AsMemory(), dims);
    }

    private static string ExtractDescr(string header)
    {
        int i = header.IndexOf("'descr':", StringComparison.Ordinal);
        return i < 0 ? header : header[i..(i + 24)];
    }

    private static int[] ParseShape(string header)
    {
        int l = header.IndexOf('(', StringComparison.Ordinal);
        int r = header.IndexOf(')', StringComparison.Ordinal);
        if (l < 0 || r < l) throw new InvalidDataException("npy header: shape not found");
        var parts = header[(l + 1)..r]
            .Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        return parts.Select(int.Parse).ToArray();
    }
}
