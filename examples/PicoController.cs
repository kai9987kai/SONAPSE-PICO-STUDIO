using System;
using System.Runtime.InteropServices;

// One instance per recurrent agent. In Unity call Dispose from OnDestroy.
public sealed class PicoController : IDisposable
{
    private const string Library = "studio_pico";
    private const CallingConvention ABI = CallingConvention.Cdecl;

    [DllImport(Library, CallingConvention = ABI)] private static extern int studio_input();
    [DllImport(Library, CallingConvention = ABI)] private static extern int studio_output();
    [DllImport(Library, CallingConvention = ABI)] private static extern IntPtr studio_create();
    [DllImport(Library, CallingConvention = ABI)] private static extern void studio_destroy(IntPtr p);
    [DllImport(Library, CallingConvention = ABI)] private static extern void studio_reset(IntPtr p);
    [DllImport(Library, CallingConvention = ABI)] private static extern int studio_step(
        IntPtr p, [In] float[] x, int count, [Out] float[] y, int outputCount);

    private IntPtr ptr;
    public readonly int InputSize;
    public readonly float[] Logits;

    public PicoController()
    {
        InputSize = studio_input();
        Logits = new float[studio_output()];
        ptr = studio_create();
        if (ptr == IntPtr.Zero) throw new InvalidOperationException("Unable to load model");
    }

    public int Step(float[] observation)
    {
        if (ptr == IntPtr.Zero) throw new ObjectDisposedException("PicoController");
        if (observation == null || observation.Length != InputSize)
            throw new ArgumentException("Wrong observation length");
        int action = studio_step(ptr, observation, InputSize, Logits, Logits.Length);
        if (action < 0) throw new InvalidOperationException("Inference error " + action);
        return action;
    }

    public void Reset()
    {
        if (ptr == IntPtr.Zero) throw new ObjectDisposedException("PicoController");
        studio_reset(ptr);
    }

    public void Dispose()
    {
        if (ptr != IntPtr.Zero) studio_destroy(ptr);
        ptr = IntPtr.Zero;
    }
}

#if STUDIO_TEST
public static class SmokeTest
{
    public static void Main()
    {
        using (var agent = new PicoController())
        {
            float[] input = new float[agent.InputSize];
            for (int t = 0; t < 2; ++t)
            {
                for (int i = 0; i < input.Length; ++i) input[i] = t;
                Console.Write(agent.Step(input));
                foreach (float y in agent.Logits)
                    Console.Write(" " + y.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
                Console.WriteLine();
            }
            agent.Reset();
        }
    }
}
#endif
