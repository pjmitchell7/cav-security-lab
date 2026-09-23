<#
.SYNOPSIS
Give the CAVLAB desktop shortcut the same logo and app identity as its window.
.DESCRIPTION
Backs up each existing matching shortcut before changing it. Updates pinned
shortcuts only when target, arguments, and working directory all match exactly.
Does not pin applications, restart Explorer, or touch running application windows.
#>
[CmdletBinding()]
param(
    [string]$RepositoryPath = (Split-Path -Parent $PSScriptRoot),
    [string]$PythonwPath = 'C:\carla\venv37\Scripts\pythonw.exe',
    [string]$ShortcutPath = '',
    [switch]$SkipMatchingPinned
)

$ErrorActionPreference = 'Stop'
$appUserModelId = 'CAVLAB.SimControl' # Match cavlab/windows_identity.py.
$launchArguments = '-m cavlab.carla_gui'
$repositoryFullPath = (Resolve-Path -LiteralPath $RepositoryPath).Path
$pythonwFullPath = (Resolve-Path -LiteralPath $PythonwPath).Path
$iconFullPath = (Resolve-Path -LiteralPath (Join-Path $repositoryFullPath 'assets\cavlab-guidance.ico')).Path
if ([string]::IsNullOrWhiteSpace($ShortcutPath)) {
    $ShortcutPath = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'CAVLAB Sim Control.lnk'
}
$shortcutFullPath = [IO.Path]::GetFullPath($ShortcutPath)
if ([IO.Path]::GetExtension($shortcutFullPath) -ine '.lnk') {
    throw 'ShortcutPath must identify a .lnk file.'
}

# A shell link exposes IPropertyStore. Save the explicit AppUserModelID in the
# .lnk itself so Windows associates its taskbar group with the correct shortcut.
# https://learn.microsoft.com/en-us/windows/win32/shell/appids
if (-not ('CavlabShortcut.Identity' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

namespace CavlabShortcut {
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    public struct PropertyKey { public Guid FormatId; public uint PropertyId; }

    [StructLayout(LayoutKind.Explicit, Size = 24)]
    public struct PropVariant {
        [FieldOffset(0)] public ushort Type;
        [FieldOffset(8)] public IntPtr Pointer;
    }

    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IPropertyStore {
        [PreserveSig] int GetCount(out uint count);
        [PreserveSig] int GetAt(uint index, out PropertyKey key);
        [PreserveSig] int GetValue(ref PropertyKey key, out PropVariant value);
        [PreserveSig] int SetValue(ref PropertyKey key, ref PropVariant value);
        [PreserveSig] int Commit();
    }

    public static class Identity {
        private static PropertyKey AppIdKey() {
            return new PropertyKey {
                FormatId = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"),
                PropertyId = 5
            };
        }
        private static object Load(string path, int mode) {
            Type linkType = Type.GetTypeFromCLSID(new Guid("00021401-0000-0000-C000-000000000046"));
            object link = Activator.CreateInstance(linkType);
            try { ((IPersistFile)link).Load(path, mode); return link; }
            catch { Marshal.FinalReleaseComObject(link); throw; }
        }
        public static void Set(string path, string appId) {
            object link = Load(path, 2);
            PropVariant value = new PropVariant { Type = 31, Pointer = Marshal.StringToCoTaskMemUni(appId) };
            try {
                PropertyKey key = AppIdKey();
                IPropertyStore store = (IPropertyStore)link;
                Marshal.ThrowExceptionForHR(store.SetValue(ref key, ref value));
                Marshal.ThrowExceptionForHR(store.Commit());
                ((IPersistFile)link).Save(path, true);
            } finally {
                Marshal.FreeCoTaskMem(value.Pointer);
                Marshal.FinalReleaseComObject(link);
            }
        }
        public static string Get(string path) {
            object link = Load(path, 0);
            PropVariant value = new PropVariant();
            try {
                PropertyKey key = AppIdKey();
                Marshal.ThrowExceptionForHR(((IPropertyStore)link).GetValue(ref key, out value));
                return value.Type == 31 ? Marshal.PtrToStringUni(value.Pointer) : null;
            } finally {
                PropVariantClear(ref value);
                Marshal.FinalReleaseComObject(link);
            }
        }
        [DllImport("ole32.dll")]
        private static extern int PropVariantClear(ref PropVariant value);
        [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
        public static extern void SHChangeNotify(uint eventId, uint flags, string item1, IntPtr item2);
    }
}
'@
}

$shortcutShell = New-Object -ComObject WScript.Shell
$backupDirectory = Join-Path $repositoryFullPath ('runs\shortcut-backups\' + (Get-Date -Format 'yyyyMMdd-HHmmss-ffff'))
$changedShortcuts = [Collections.Generic.List[object]]::new()

function Test-CavlabShortcut {
    param([object]$Link)
    return ([string]::Equals($Link.TargetPath, $pythonwFullPath, [StringComparison]::OrdinalIgnoreCase) -and
            [string]::Equals($Link.WorkingDirectory.TrimEnd('\'), $repositoryFullPath.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase) -and
            $Link.Arguments.Trim() -ceq $launchArguments)
}

function Update-CavlabShortcut {
    param([string]$Path, [string]$Kind)
    $existed = Test-Path -LiteralPath $Path
    $link = $shortcutShell.CreateShortcut($Path)
    if ($existed -and -not (Test-CavlabShortcut $link)) {
        throw "Existing shortcut does not match the CAVLAB target, arguments and working directory: $Path"
    }
    $backup = $null
    if ($existed) {
        [IO.Directory]::CreateDirectory($backupDirectory) | Out-Null
        $backup = Join-Path $backupDirectory ($Kind + '-' + [IO.Path]::GetFileName($Path))
        Copy-Item -LiteralPath $Path -Destination $backup
    }
    try {
        $link.TargetPath = $pythonwFullPath
        $link.Arguments = $launchArguments
        $link.WorkingDirectory = $repositoryFullPath
        $link.IconLocation = $iconFullPath + ',0'
        $link.Description = 'Open the CAVLAB CARLA simulation control panel'
        $link.Save()
        [CavlabShortcut.Identity]::Set($Path, $appUserModelId)
        $storedId = [CavlabShortcut.Identity]::Get($Path)
        if ($storedId -cne $appUserModelId) {
            throw "Windows did not persist the expected AppUserModelID in $Path"
        }
        [CavlabShortcut.Identity]::SHChangeNotify(0x2000, 0x0005, $Path, [IntPtr]::Zero)
        $changedShortcuts.Add([pscustomobject]@{
            Path = $Path; Kind = $Kind; AppUserModelId = $storedId
            IconLocation = $link.IconLocation; Backup = $backup
        })
    } catch {
        if ($backup) {
            Copy-Item -LiteralPath $backup -Destination $Path -Force
        }
        throw
    } finally {
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($link)
    }
}

try {
    Update-CavlabShortcut -Path $shortcutFullPath -Kind 'desktop'
    if (-not $SkipMatchingPinned) {
        $pinnedDirectory = Join-Path ([Environment]::GetFolderPath('ApplicationData')) 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'
        if (Test-Path -LiteralPath $pinnedDirectory) {
            foreach ($file in Get-ChildItem -LiteralPath $pinnedDirectory -Filter '*.lnk') {
                $pinned = $shortcutShell.CreateShortcut($file.FullName)
                try { $isCavlabPinned = Test-CavlabShortcut $pinned }
                finally { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($pinned) }
                if ($isCavlabPinned) { Update-CavlabShortcut -Path $file.FullName -Kind 'pinned' }
            }
        }
    }
    $changedShortcuts | ConvertTo-Json -Depth 3
} finally {
    [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($shortcutShell)
}
