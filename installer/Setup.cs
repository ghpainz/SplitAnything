// SplitAnything setup: a single native .exe, compiled with the C# compiler that ships with Windows.
//   Setup.exe [/S] [/dir=PATH] [/nolaunch] [/noshortcuts] [/uninstall]
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Animation;
using Microsoft.Win32;

[assembly: AssemblyTitle("SplitAnything Setup")]
[assembly: AssemblyProduct("SplitAnything")]
[assembly: AssemblyVersion("1.0.0.0")]

class SetupError : Exception { public SetupError(string m) : base(m) { } }

class Engine
{
    const string UvUrl = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip";
    const string UvSha = "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f";
    const string Torch = "2.14.1";
    const string Py = "3.14";
    const string RegKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\SplitAnything";
    static readonly string[] Owned = { "app", "app.new", "app.old", "env", "python", "tools", "cache" };

    const string Marker = ".splitanything";

    public string Dir;
    public bool Shortcuts = true;
    public Action<double, string, string> Report = delegate { };
    public volatile bool Cancel;
    Process running;
    StreamWriter log;

    public static string DefaultDir()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "SplitAnything");
    }

    public void Stop()
    {
        Cancel = true;
        try { if (running != null && !running.HasExited) Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + running.Id) { CreateNoWindow = true, UseShellExecute = false }); } catch { }
    }

    void Check() { if (Cancel) throw new OperationCanceledException(); }

    public void Install()
    {
        // never mix with someone else's files: the uninstaller removes whole folders
        if (Directory.Exists(Dir) && Directory.EnumerateFileSystemEntries(Dir).Any() && !File.Exists(Path.Combine(Dir, Marker)))
            throw new SetupError("This folder contains other files. Choose an empty folder: " + Dir);
        Directory.CreateDirectory(Dir);
        File.WriteAllText(Path.Combine(Dir, Marker), "");
        string root = Path.GetPathRoot(Path.GetFullPath(Dir));
        if (new DriveInfo(root).AvailableFreeSpace < 9L << 30)
            throw new SetupError("Not enough disk space. Setup needs at least 9 GB free on drive " + root);
        using (log = new StreamWriter(Path.Combine(Dir, "setup.log"), false, Encoding.UTF8))
        {
            log.AutoFlush = true;
            Report(0.01, "Copying the app", "");
            string app = Path.Combine(Dir, "app"), fresh = app + ".new";
            if (Directory.Exists(fresh)) Directory.Delete(fresh, true);
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("app.zip"))
            using (var z = new ZipArchive(s)) z.ExtractToDirectory(fresh);
            string old = app + ".old";
            if (Directory.Exists(old)) Directory.Delete(old, true);
            if (Directory.Exists(app))
                try { Directory.Move(app, old); }
                catch (IOException) { throw new SetupError("SplitAnything seems to be open. Close it and try again."); }
            Directory.Move(fresh, app);
            if (Directory.Exists(old)) try { Directory.Delete(old, true); } catch { }

            string tools = Path.Combine(Dir, "tools"), uv = Path.Combine(tools, "uv.exe");
            Directory.CreateDirectory(tools);
            if (!File.Exists(uv)) FetchUv(tools);
            Check();

            string env = Path.Combine(Dir, "env"), python = Path.Combine(env, "Scripts", "python.exe");
            Report(0.06, "Preparing Python", "");
            Run(uv, "python install " + Py, "", 0.06, 0.10, 0);
            if (!File.Exists(python)) Run(uv, "venv --python " + Py + " \"" + env + "\"", "", 0.10, 0.12, 0);
            string build = TorchBuild();
            string gpu = build == "cpu" ? "No suitable NVIDIA card found, using the processor version" : "NVIDIA acceleration";
            Report(0.12, "Downloading the AI engine", gpu);
            Run(uv, "pip install --python \"" + python + "\" torch==" + Torch + "+" + build + " --index-url https://download.pytorch.org/whl/" + build,
                "Downloading the AI engine", 0.12, 0.85, build == "cpu" ? 0.5e9 : 5.2e9);
            Report(0.86, "Installing audio libraries", "");
            Run(uv, "pip install --python \"" + python + "\" -r \"" + Path.Combine(app, "requirements.txt") + "\"", "", 0.86, 0.95, 0);
            Report(0.96, "Checking the installation", "");
            Run(python, "-c \"import splitanything.pipeline, splitanything.server, webview, av\"", "", 0.96, 0.98, 0);
            try { Directory.Delete(Path.Combine(Dir, "cache"), true); } catch { }
            Finish(app);
            Report(1, "Ready", "");
        }
    }

    void FetchUv(string tools)
    {
        Report(0.03, "Downloading the setup tool", "");
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        string zip = Path.Combine(tools, "uv.zip");
        try { using (var w = new WebClient()) w.DownloadFile(UvUrl, zip); }
        catch (WebException) { throw new SetupError("Can't reach the internet. Check your connection and try again."); }
        string hash;
        using (var sha = SHA256.Create()) using (var f = File.OpenRead(zip))
            hash = BitConverter.ToString(sha.ComputeHash(f)).Replace("-", "").ToLowerInvariant();
        if (hash != UvSha) { File.Delete(zip); throw new SetupError("The downloaded setup tool could not be verified. Try again."); }
        using (var z = ZipFile.OpenRead(zip))
            z.Entries.First(e => e.Name == "uv.exe").ExtractToFile(Path.Combine(tools, "uv.exe"), true);
        File.Delete(zip);
    }

    static string TorchBuild()
    {
        try
        {
            var p = Process.Start(new ProcessStartInfo("nvidia-smi", "--query-gpu=driver_version,memory.total --format=csv,noheader,nounits") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true });
            string line = p.StandardOutput.ReadLine();
            p.WaitForExit(8000);
            string[] v = line.Split(',');
            int driver = int.Parse(v[0].Trim().Split('.')[0]), memory = int.Parse(v[1].Trim());
            if (memory < 3500) return "cpu";
            if (driver >= 580) return "cu130";
            if (driver >= 560) return "cu126";
        }
        catch { }
        return "cpu";
    }

    void Run(string exe, string args, string title, double from, double to, double expect)
    {
        Check();
        log.WriteLine("> " + exe + " " + args);
        var info = new ProcessStartInfo(exe, args) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true, RedirectStandardOutput = true, WorkingDirectory = Path.Combine(Dir, "app") };
        info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = Path.Combine(Dir, "python");
        info.EnvironmentVariables["UV_CACHE_DIR"] = Path.Combine(Dir, "cache");
        info.EnvironmentVariables["UV_PYTHON_PREFERENCE"] = "only-managed";
        info.EnvironmentVariables["UV_NO_CONFIG"] = "1";
        info.EnvironmentVariables["UV_HTTP_TIMEOUT"] = "120";
        info.EnvironmentVariables["UV_PYTHON_INSTALL_BIN"] = "0";
        info.EnvironmentVariables["UV_PYTHON_INSTALL_REGISTRY"] = "0";
        var last = new Queue<string>();
        DataReceivedEventHandler on = (s, e) => { if (e.Data == null) return; lock (last) { log.WriteLine(e.Data); last.Enqueue(e.Data); if (last.Count > 6) last.Dequeue(); } };
        using (var p = running = new Process { StartInfo = info })
        {
            p.OutputDataReceived += on; p.ErrorDataReceived += on;
            p.Start(); p.BeginErrorReadLine(); p.BeginOutputReadLine();
            string cache = Path.Combine(Dir, "cache");
            double before = expect > 0 ? Size(cache) : 0;
            while (!p.WaitForExit(1500))
                if (expect > 0)
                {
                    double got = Math.Max(0, Size(cache) - before);
                    Report(from + (to - from) * Math.Min(0.98, got / expect), title, (got / 1e9).ToString("0.0") + " GB processed");
                }
            p.WaitForExit();
            Check();
            if (p.ExitCode != 0)
            {
                string all = string.Join("\n", last);
                bool net = all.IndexOf("connect", StringComparison.OrdinalIgnoreCase) >= 0 || all.IndexOf("timed out", StringComparison.OrdinalIgnoreCase) >= 0 || all.IndexOf("dns", StringComparison.OrdinalIgnoreCase) >= 0;
                throw new SetupError(net ? "The download was interrupted. Check your connection and try again." : "Setup could not finish. Details: " + Path.Combine(Dir, "setup.log"));
            }
        }
        running = null;
        Report(to, title, "");
    }

    static double Size(string dir)
    {
        try { return new DirectoryInfo(dir).EnumerateFiles("*", SearchOption.AllDirectories).Sum(f => { try { return (double)f.Length; } catch { return 0; } }); } catch { return 0; }
    }

    static string[] Links()
    {
        return new[] { Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "SplitAnything.lnk"),
                       Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "SplitAnything.lnk") };
    }

    void Finish(string app)
    {
        string un = Path.Combine(Dir, "Uninstall.exe"), me = Assembly.GetExecutingAssembly().Location;
        if (!string.Equals(Path.GetFullPath(me), Path.GetFullPath(un), StringComparison.OrdinalIgnoreCase)) File.Copy(me, un, true);
        if (!Shortcuts) return;
        Type t = Type.GetTypeFromProgID("WScript.Shell");
        dynamic shell = Activator.CreateInstance(t);
        foreach (string link in Links())
        {
            dynamic s = shell.CreateShortcut(link);
            s.TargetPath = Path.Combine(Dir, "env", "Scripts", "pythonw.exe");
            s.Arguments = "-m splitanything";
            s.WorkingDirectory = app;
            s.IconLocation = Path.Combine(app, "splitanything", "web", "icon.ico");
            s.Description = "Vocal, harmony and chord splitter";
            s.Save();
        }
        using (var k = Registry.CurrentUser.CreateSubKey(RegKey))
        {
            k.SetValue("DisplayName", "SplitAnything"); k.SetValue("DisplayVersion", "1.0.0"); k.SetValue("Publisher", "SplitAnything");
            k.SetValue("InstallLocation", Dir); k.SetValue("DisplayIcon", Path.Combine(app, "splitanything", "web", "icon.ico"));
            k.SetValue("UninstallString", "\"" + un + "\" /uninstall"); k.SetValue("NoModify", 1); k.SetValue("NoRepair", 1);
        }
    }

    public void Launch()
    {
        Process.Start(new ProcessStartInfo(Path.Combine(Dir, "env", "Scripts", "pythonw.exe"), "-m splitanything") { WorkingDirectory = Path.Combine(Dir, "app"), UseShellExecute = false });
    }

    // Removes only what setup itself created. Models and separated songs live elsewhere and stay.
    public void Uninstall()
    {
        if (!File.Exists(Path.Combine(Dir, Marker))) throw new SetupError("No SplitAnything installation found here: " + Dir);
        for (int i = 0; i < Owned.Length; i++)
        {
            Report((double)i / Owned.Length, "Uninstalling", "");
            string d = Path.Combine(Dir, Owned[i]);
            if (Directory.Exists(d))
                try { Directory.Delete(d, true); }
                catch (Exception) { throw new SetupError("SplitAnything seems to be open. Close it and try again."); }
        }
        if (Shortcuts)
        {
            foreach (string l in Links()) if (File.Exists(l)) File.Delete(l);
            Registry.CurrentUser.DeleteSubKeyTree(RegKey, false);
        }
        File.Delete(Path.Combine(Dir, "setup.log"));
        File.Delete(Path.Combine(Dir, Marker));
        // this exe cannot delete itself while running
        Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 3 127.0.0.1 >nul & del \"" + Path.Combine(Dir, "Uninstall.exe") + "\" & rmdir \"" + Dir + "\"") { CreateNoWindow = true, UseShellExecute = false, WorkingDirectory = Path.GetTempPath() });
        Report(1, "Uninstalled", "");
    }
}

class Program
{
    static T Find<T>(Window w, string n) where T : class { return w.FindName(n) as T; }

    [STAThread]
    static int Main(string[] a)
    {
        Func<string, bool> has = f => a.Any(x => x.Equals(f, StringComparison.OrdinalIgnoreCase));
        bool un = has("/uninstall");
        var en = new Engine { Dir = Engine.DefaultDir(), Shortcuts = !has("/noshortcuts") };
        string dir = a.FirstOrDefault(x => x.StartsWith("/dir=", StringComparison.OrdinalIgnoreCase));
        if (un) en.Dir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        if (dir != null) en.Dir = Path.GetFullPath(dir.Substring(5).Trim('"'));
        if (has("/S"))
        {
            try { if (un) en.Uninstall(); else { en.Install(); if (!has("/nolaunch")) en.Launch(); } return 0; }
            catch (Exception e) { try { File.AppendAllText(Path.Combine(en.Dir, "setup.log"), "\nERROR: " + e.Message); } catch { } return 1; }
        }
        Window w;
        using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("Setup.xaml")) w = (Window)XamlReader.Load(s);
        var go = Find<Button>(w, "Go"); var close = Find<Button>(w, "Close"); var title = Find<TextBlock>(w, "Title1"); var sub = Find<TextBlock>(w, "Sub");
        var bar = Find<ScaleTransform>(w, "Bar"); var track = Find<FrameworkElement>(w, "Track"); var note = Find<TextBlock>(w, "Note");
        bool busy = false, done = false;
        if (un) { title.Text = "Uninstall SplitAnything?"; sub.Text = "The app is removed. Your split voices and the models stay in the SplitAnything-runtime folder."; go.Content = "Uninstall"; note.Text = ""; }
        else if (Directory.Exists(Path.Combine(en.Dir, "app"))) { title.Text = "Update SplitAnything?"; go.Content = "Update"; }
        w.MouseLeftButtonDown += (s, e) => { try { w.DragMove(); } catch { } };
        close.Click += (s, e) => w.Close();
        w.Closing += (s, e) =>
        {
            if (!busy) return;
            if (MessageBox.Show(w, "Setup is still running. Stop it?", "SplitAnything", MessageBoxButton.YesNo) == MessageBoxResult.No) e.Cancel = true; else en.Stop();
        };
        en.Report = (p, t, d) => w.Dispatcher.BeginInvoke(new Action(() =>
        {
            title.Text = t; sub.Text = d;
            bar.BeginAnimation(ScaleTransform.ScaleXProperty, new DoubleAnimation(p, TimeSpan.FromMilliseconds(900)) { EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut } });
        }));
        go.Click += (s, e) =>
        {
            if (done) { if (!un) en.Launch(); w.Close(); return; }
            busy = true; en.Cancel = false; go.Visibility = Visibility.Collapsed; track.Visibility = Visibility.Visible; note.Text = un ? "" : "This takes 5-20 minutes, depending on your internet speed.";
            new Thread(() =>
            {
                string error = null;
                try { if (un) en.Uninstall(); else en.Install(); }
                catch (OperationCanceledException) { return; }
                catch (SetupError x) { error = x.Message; }
                catch (Exception x) { error = "Unexpected error: " + x.Message; }
                w.Dispatcher.BeginInvoke(new Action(() =>
                {
                    busy = false; done = error == null; go.Visibility = Visibility.Visible; note.Text = "";
                    track.Visibility = Visibility.Collapsed;
                    if (error != null) { title.Text = "Setup stopped"; sub.Text = error; go.Content = "Try again"; }
                    else { title.Text = un ? "Uninstalled" : "Setup complete"; sub.Text = un ? "" : "The models are downloaded once, with your first split (3 GB)."; go.Content = un ? "Close" : "Open SplitAnything"; }
                }));
            }) { IsBackground = true }.Start();
        };
        w.ShowDialog();
        return done ? 0 : 1;
    }
}
